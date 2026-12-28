#!/usr/bin/env python3
"""Resident line-JSON helper for hindsight-ai/hs-decide-1-flash (checkpoint 1127) on Apple Silicon MLX.

One JSON object per stdin line, one JSON object per stdout line:

  {"cmd":"ping"}                                  -> model identity and protocol version
  {"cmd":"status"}                                -> residency, weights, peak Metal, request counters
  {"cmd":"evict"}                                 -> unloads the MLX weights (registry stays warm)
  {"cmd":"infer","request":{...},"long_side":512} -> one forward pass, zero generated tokens
  {"cmd":"shutdown"}                              -> exits 0

The request holds state, typed questions and image assets (base64, or a relative path inside a
configured --asset-root). The prompt layout, the single-pass colon readout and the option codes are
those of the Apache-2.0 hs-decide-1-flash serving package (serving/hindsight_decision
typed_render.py, typed.py, images.py); the forward pass is the verified mlx-vlm qwen3_5 multimodal
model (vision tower + 24-layer hybrid backbone + tied head) because the upstream DecisionModel and
MlxDecisionModel load a text-only backbone and ignore pixel_values.

Fail-loud: a missing or tampered bundle, or an unavailable MLX runtime, prints
{"ok":false,"code":"MODEL_NOT_INSTALLED","error":"..."} and exits 4. There is no text-only, Vision
or non-neural fallback.
"""
from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import io
import json
import math
import os
import re
import string
import sys
import time
from pathlib import Path

MODEL_ID = "hs-decide-1-flash"
MODEL_REPO = "hindsight-ai/hs-decide-1-flash"
MODEL_SUBDIR = "hs-decide-1-flash"
MODEL_LICENSE = "Apache-2.0"
MODEL_BACKEND = "mlx-q8"
CHECKPOINT_TAG = "1127"
CHECKPOINT_COMMIT = "209dd164ddc8a203674cd15394a6aadb5896f960"
PROMPT_VERSION = 2
PROTOCOL = 1
EXIT_MODEL_NOT_INSTALLED = 4
QUANT_GROUP_SIZE = 64
DEFAULT_LONG_SIDE = 512
FAST_LONG_SIDE = 384
MAX_IMAGES = 32
MAX_REQUEST_TOKENS = 131072
MAX_ASSET_BYTES = 32 * 1024 * 1024
MAX_CHOICE_OPTIONS = 255
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 10
KINDS = ("noul", "score", "choice")

NOUL_CODES = ("no", "yes")
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
VISION_TOKENS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
MARKER = " IMGMARKERZQ"
RASTER_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF")
ORIENTATION_TAG = 0x0112
SIDEWAYS = (5, 6, 7, 8)
TURNS = {
    2: "FLIP_LEFT_RIGHT",
    3: "ROTATE_180",
    4: "FLIP_TOP_BOTTOM",
    5: "TRANSPOSE",
    6: "ROTATE_270",
    7: "TRANSVERSE",
    8: "ROTATE_90",
}

NOUL_REVIEW_LOW = 0.35
NOUL_REVIEW_HIGH = 0.65
ROUTE_MIN_CONFIDENCE = 0.2
DEFAULT_POLICY = {
    "noul": {"low": NOUL_REVIEW_LOW, "high": NOUL_REVIEW_HIGH},
    "score": {"min_confidence": ROUTE_MIN_CONFIDENCE},
    "choice": {"min_confidence": ROUTE_MIN_CONFIDENCE},
}

MODEL_FILES = {
    "model.safetensors": (
        1706030528,
        "ce12180edeec1a17b97f874f95d58e49cc04e7a113bc38e573f8802a467dee56",
    ),
    "decision.json": (
        240,
        "1a4e3fcb2b64768373f03406bb1e352ce40a278e6e510db7d897bf0c519be17e",
    ),
    "config.json": (
        10613,
        "4e5dff18564f80faec47129afb868b0a72d431488f0f59a79c2acb7cb1d2868e",
    ),
    "tokenizer.json": (
        12807982,
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ),
    "tokenizer_config.json": (
        13757,
        "c246f655ba11a993cdff6b9dc6619716babf95c40b0095d49b062ba0fe968e8c",
    ),
    "preprocessor_config.json": (
        390,
        "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    ),
    "chat_template.jinja": (
        7755,
        "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    ),
}

DECISION_CONTRACT = {
    "prompt_version": 2,
    "typed": {
        "codes": "pairs",
        "question_labels": "positions",
        "truncate": False,
        "plain_text": True,
        "max_request_tokens": 131072,
    },
    "start": "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17",
}

CONFIG_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
CONFIG_TEXT_LAYERS = 24
CONFIG_LINEAR_LAYERS = 18
CONFIG_FULL_LAYERS = 6
CONFIG_VISION_DEPTH = 12
CONFIG_PATCH_SIZE = 16
CONFIG_SPATIAL_MERGE = 2


class ModelIntegrityError(RuntimeError):
    """The model bundle is missing or does not match the verified manifest."""


class RuntimeUnavailable(RuntimeError):
    """The MLX runtime or its frontend libraries are not installed."""


class RequestError(ValueError):
    """A request breaks the typed-request rules; the helper answers BAD_REQUEST and stays up."""


class ForwardError(RuntimeError):
    """The forward pass failed; the helper answers DECISION_FAILED and stays up."""




def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Lowercase hex SHA-256 of a file, streamed so the 1.7 GB weights never sit in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def validate_decision(doc) -> None:
    """Refuses any decision.json that is not the exact verified prompt contract."""
    if not isinstance(doc, dict):
        raise ModelIntegrityError("decision.json root is not a JSON object")
    actual = json.dumps(doc, sort_keys=True, ensure_ascii=False)
    expected = json.dumps(DECISION_CONTRACT, sort_keys=True, ensure_ascii=False)
    if actual != expected:
        raise ModelIntegrityError(
            "decision.json does not match the verified prompt contract "
            "(prompt_version 2, typed codes=pairs / question_labels=positions / truncate=false / "
            "plain_text=true / max_request_tokens=131072)"
        )


def validate_config(config) -> None:
    """Refuses a config.json whose architecture differs from the measured hs-decide-1-flash graph."""
    if not isinstance(config, dict):
        raise ModelIntegrityError("config.json root is not a JSON object")
    arch = config.get("architectures")
    if arch != [CONFIG_ARCHITECTURE]:
        raise ModelIntegrityError(
            f"config.json architectures {arch!r} != [{CONFIG_ARCHITECTURE!r}]"
        )
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ModelIntegrityError("config.json has no text_config object")
    layers = text.get("layer_types")
    if not isinstance(layers, list) or len(layers) != CONFIG_TEXT_LAYERS:
        raise ModelIntegrityError(
            f"config.json text_config.layer_types must list {CONFIG_TEXT_LAYERS} layers"
        )
    linear = sum(1 for layer in layers if layer == "linear_attention")
    full = sum(1 for layer in layers if layer == "full_attention")
    if linear != CONFIG_LINEAR_LAYERS or full != CONFIG_FULL_LAYERS or linear + full != len(layers):
        raise ModelIntegrityError(
            f"config.json text layers are {linear} linear_attention + {full} full_attention, "
            f"expected {CONFIG_LINEAR_LAYERS} + {CONFIG_FULL_LAYERS}"
        )
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ModelIntegrityError("config.json has no vision_config object")
    if vision.get("depth") != CONFIG_VISION_DEPTH:
        raise ModelIntegrityError(
            f"config.json vision_config.depth {vision.get('depth')!r} != {CONFIG_VISION_DEPTH}"
        )
    if vision.get("patch_size") != CONFIG_PATCH_SIZE:
        raise ModelIntegrityError(
            f"config.json vision_config.patch_size {vision.get('patch_size')!r} != {CONFIG_PATCH_SIZE}"
        )
    if vision.get("spatial_merge_size") != CONFIG_SPATIAL_MERGE:
        raise ModelIntegrityError(
            "config.json vision_config.spatial_merge_size "
            f"{vision.get('spatial_merge_size')!r} != {CONFIG_SPATIAL_MERGE}"
        )


def verify_bundle(model_dir) -> dict:
    """Checks every manifest file's size and SHA-256 plus the decision.json and config.json contracts."""
    root = Path(model_dir)
    if not root.is_dir():
        raise ModelIntegrityError(f"model directory not found: {root}")
    for name, (size, digest) in MODEL_FILES.items():
        path = root / name
        if not path.is_file():
            raise ModelIntegrityError(f"missing required model file: {name}")
        actual_size = path.stat().st_size
        if actual_size != size:
            raise ModelIntegrityError(
                f"size mismatch on {name}: expected {size} bytes, got {actual_size}"
            )
        actual_digest = sha256_file(path)
        if actual_digest != digest:
            raise ModelIntegrityError(
                f"SHA256 mismatch on {name}: expected {digest}, got {actual_digest}"
            )
    try:
        decision = json.loads((root / "decision.json").read_text(encoding="utf-8"))
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelIntegrityError(f"cannot read decision.json/config.json: {exc}") from exc
    validate_decision(decision)
    validate_config(config)
    return {
        "model": MODEL_ID,
        "repo": MODEL_REPO,
        "tag": CHECKPOINT_TAG,
        "checkpoint_commit": CHECKPOINT_COMMIT,
        "prompt_version": PROMPT_VERSION,
        "model_dir": str(root),
        "files_verified": len(MODEL_FILES),
        "model_sha256": MODEL_FILES["model.safetensors"][1],
    }


def default_model_dir() -> Path:
    """$BLAZINGTABLE_MODELS/hs-decide-1-flash, else $HOME/.local/share/blazingtable/models/..."""
    env_models = os.environ.get("BLAZINGTABLE_MODELS", "")
    if env_models:
        return Path(env_models) / MODEL_SUBDIR
    home = os.environ.get("HOME", "")
    return Path(home) / ".local" / "share" / "blazingtable" / "models" / MODEL_SUBDIR




def content_text(value) -> str:
    """Text as is, structured content as compact JSON with non-ASCII kept, missing as empty."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def state_text(state) -> str:
    """A text state as is, a structured one as JSON with non-ASCII kept (Python default spacing)."""
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def placeholder_order(names) -> list:
    """Placeholders longest first, then by name, so one that begins another is never matched inside it."""
    return sorted(names, key=lambda name: (-len(name), name))


def placeholder_pattern(names) -> re.Pattern:
    ordered = placeholder_order(names)
    return re.compile("|".join(re.escape(name) for name in ordered) if ordered else "(?!)")


def key_pattern(names) -> re.Pattern:
    ordered = placeholder_order(names)
    if not ordered:
        return re.compile("(?!)")
    return re.compile("|".join(rf"(?<!\w){re.escape(name)}(?!\w)" for name in ordered))


def substituted(value, pattern, words):
    """Replaces every placeholder string in the value tree (keys are never substituted)."""
    if isinstance(value, str):
        return pattern.sub(lambda match: words[match.group(0)], value)
    if isinstance(value, list):
        return [substituted(item, pattern, words) for item in value]
    if isinstance(value, dict):
        return {key: substituted(item, pattern, words) for key, item in value.items()}
    return value


def count_placeholders(value, pattern) -> int:
    """How many image mentions the pattern finds in the string values of the request tree."""
    if isinstance(value, str):
        return sum(1 for _ in pattern.finditer(value))
    total = 0
    if isinstance(value, list):
        for item in value:
            total += count_placeholders(item, pattern)
    elif isinstance(value, dict):
        for item in value.values():
            total += count_placeholders(item, pattern)
    return total


def placeholders_in_keys(value, pattern) -> set:
    """The placeholders that stand inside a dictionary key anywhere in the tree."""
    found = set()
    if isinstance(value, list):
        for item in value:
            found |= placeholders_in_keys(item, pattern)
    elif isinstance(value, dict):
        for key, item in value.items():
            found |= {match.group(0) for match in pattern.finditer(key)}
            found |= placeholders_in_keys(item, pattern)
    return found


def mentions_in(value, pattern) -> set:
    """The placeholders named by the string values of the request tree."""
    found = set()
    if isinstance(value, str):
        found |= {match.group(0) for match in pattern.finditer(value)}
    elif isinstance(value, list):
        for item in value:
            found |= mentions_in(item, pattern)
    elif isinstance(value, dict):
        for item in value.values():
            found |= mentions_in(item, pattern)
    return found


def marker_word(index: int) -> str:
    return f"{MARKER}{index}Z0"


def mark_request(request) -> tuple:
    """Replaces each asset mention in the state and question text by its marker word.

    Returns (marked_state, marked_questions, ordered_names). Every asset must be named at least
    once, no placeholder may sit in a key, and the mention count may not exceed MAX_IMAGES.
    """
    assets = request.get("assets")
    if not isinstance(assets, dict) or not assets:
        raise RequestError("a decisional request needs at least one image asset")
    names = list(assets)
    if any(name == "" for name in names):
        raise RequestError("an asset name must not be empty")
    if len(names) > MAX_IMAGES:
        raise RequestError(f"{len(names)} assets is over the {MAX_IMAGES}-image limit")
    state = request.get("state")
    questions = request.get("questions")
    own = {"state": state, "questions": questions}
    dump = json.dumps(own, ensure_ascii=False)
    if MARKER.strip() in dump:
        raise RequestError(f"the request text contains the reserved word {MARKER.strip()}")
    pattern = placeholder_pattern(names)
    keys = key_pattern(names)
    parts = [state]
    if isinstance(questions, dict):
        for name, question in questions.items():
            if not isinstance(question, dict):
                continue
            parts += [question.get("instructions"), question.get("criteria")]
            if keys.search(name):
                raise RequestError(f"a placeholder stands inside the question name {name!r}")
    keyed = sorted(placeholders_in_keys(parts, keys))
    if keyed:
        raise RequestError(f"a placeholder stands inside a key: {', '.join(keyed)}")
    used = count_placeholders(own, pattern)
    if used > MAX_IMAGES:
        raise RequestError(f"{used} image mentions is over the {MAX_IMAGES}-mention limit")
    if used == 0:
        raise RequestError("no image mention in state or questions: this model is never asked text-only")
    unused = sorted(set(names) - mentions_in(own, pattern))
    if unused:
        raise RequestError(f"{len(unused)} asset(s) are named by no text: {', '.join(unused)}")
    ordered = placeholder_order(names)
    words = {name: marker_word(index) for index, name in enumerate(ordered)}
    marked = substituted(own, pattern, words)
    return marked["state"], marked["questions"], ordered




_SINGLE_TOKEN: dict = {}
_PAIR_CODES: dict = {}
_ADDED_VOCAB: dict = {}


def single_token(tokenizer, text: str):
    """The one token id text encodes to, or None when it takes several."""
    table = _SINGLE_TOKEN.setdefault(id(tokenizer), {})
    if text not in table:
        ids = tokenizer.encode(text, add_special_tokens=False)
        table[text] = ids[0] if len(ids) == 1 else None
    return table[text]


def pair_codes(tokenizer) -> tuple:
    """A..Z then the two-letter codes that are one token both bare and after a space, up to 255."""
    cached = _PAIR_CODES.get(id(tokenizer))
    if cached is not None:
        return cached
    codes = list(string.ascii_uppercase)
    for first in string.ascii_uppercase:
        for second in string.ascii_uppercase:
            code = first + second
            if single_token(tokenizer, code) is not None and single_token(tokenizer, " " + code) is not None:
                codes.append(code)
    if len(codes) < MAX_CHOICE_OPTIONS:
        raise RuntimeUnavailable(f"only {len(codes)} single-token option codes in this tokenizer")
    _PAIR_CODES[id(tokenizer)] = tuple(codes[:MAX_CHOICE_OPTIONS])
    return _PAIR_CODES[id(tokenizer)]


def spellings(code: str) -> tuple:
    """Every single-token spelling an answer code is read under, bare and after a space."""
    if code in NOUL_CODES:
        return (code, code.capitalize(), " " + code, " " + code.capitalize())
    return (code, " " + code)


def added_vocab(tokenizer) -> tuple:
    """The tokenizer's added (control) tokens, longest first."""
    cached = _ADDED_VOCAB.get(id(tokenizer))
    if cached is not None:
        return cached
    getter = getattr(tokenizer, "get_added_vocab", None)
    vocab = getter() if getter is not None else {}
    tokens = tuple(sorted(vocab, key=len, reverse=True)) if vocab else ()
    _ADDED_VOCAB[id(tokenizer)] = tokens
    return tokens


class CodeTable:
    """Single-token answer codes for one tokenizer: no/yes, the digits and the pair alphabet."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pairs = pair_codes(tokenizer)

    def codes_for(self, kind: str, option_count: int) -> tuple:
        if kind == "noul":
            return NOUL_CODES
        if kind == "score":
            return tuple(str(index) for index in range(option_count))
        return self.pairs[:option_count]

    def alias_group(self, code: str) -> list:
        """The token ids of one code's single-token spellings: the classifier columns it is read at."""
        ids: list = []
        for form in spellings(code):
            token = single_token(self.tokenizer, form)
            if token is not None and token not in ids:
                ids.append(token)
        if not ids:
            raise RequestError(f"answer code {code!r} is not a single token in this tokenizer")
        return ids


def classifier_ids(tokenizer) -> list:
    """Every token id an answer can be read at, each once: no/yes, 0..9, then the choice codes."""
    codes = list(NOUL_CODES) + [str(digit) for digit in range(MAX_SCORE_LEVELS)]
    codes += list(pair_codes(tokenizer))
    ids: list = []
    for code in codes:
        for form in spellings(code):
            token = single_token(tokenizer, form)
            if token is not None and token not in ids:
                ids.append(token)
    return ids


def typed_questions(questions, table: CodeTable) -> list:
    """Validates the typed question map and returns one normalized definition per question."""
    if not isinstance(questions, dict) or not questions:
        raise RequestError("a request needs at least one typed question")
    out = []
    for index, (name, question) in enumerate(questions.items(), 1):
        if not isinstance(question, dict):
            raise RequestError(f"question '{name}' must be an object")
        kind = question.get("type")
        if kind not in KINDS:
            raise RequestError(
                f"question '{name}': unsupported type {kind!r}; expected one of {', '.join(KINDS)}"
            )
        instructions = content_text(question.get("instructions"))
        criteria = question.get("criteria")
        if kind == "noul":
            if criteria is None:
                descriptions = ["", ""]
            elif isinstance(criteria, dict):
                descriptions = [content_text(criteria.get("false")), content_text(criteria.get("true"))]
            else:
                raise RequestError(
                    f"question '{name}': noul criteria must be an object with true/false descriptions"
                )
            options = ["false", "true"]
        elif kind == "score":
            if not isinstance(criteria, list) or not (MIN_SCORE_LEVELS <= len(criteria) <= MAX_SCORE_LEVELS):
                raise RequestError(
                    f"question '{name}': a score needs a criteria list of {MIN_SCORE_LEVELS} to "
                    f"{MAX_SCORE_LEVELS} levels"
                )
            options = [str(level) for level in range(len(criteria))]
            descriptions = [content_text(level) for level in criteria]
        else:
            if not isinstance(criteria, dict) or not (2 <= len(criteria) <= MAX_CHOICE_OPTIONS):
                raise RequestError(
                    f"question '{name}': a choice needs 2 to {MAX_CHOICE_OPTIONS} options"
                )
            options = list(criteria)
            descriptions = [content_text(criteria[key]) for key in options]
        codes = table.codes_for(kind, len(options))
        out.append(
            {
                "id": name,
                "label": f"Q{index}",
                "kind": kind,
                "instructions": instructions,
                "options": options,
                "descriptions": descriptions,
                "codes": codes,
                "groups": [table.alias_group(code) for code in codes],
            }
        )
    return out


def enc_ids(tokenizer, text: str) -> list:
    return tokenizer.encode(text, add_special_tokens=False)


def user_ids(tokenizer, text: str) -> list:
    """Plain text encoded with no control token: added tokens in request text are refused outright."""
    if not text:
        return []
    tokens = added_vocab(tokenizer)
    if tokens and any(token in text for token in tokens):
        raise RequestError("request text contains a tokenizer control token; refusing to encode it as one")
    return tokenizer.encode(text, add_special_tokens=False)


def render_prompt(tokenizer, state, question_defs: list) -> tuple:
    """Token ids of the chat-framed request and the readout slot (the ':' ending each Qn line)."""
    def block(question) -> list:
        ids = user_ids(tokenizer, f"[{question['label']}] ({question['kind']}) ")
        ids += user_ids(tokenizer, question["instructions"]) + enc_ids(tokenizer, "\n")
        for code, key, description in zip(question["codes"], question["options"], question["descriptions"]):
            ids += enc_ids(tokenizer, "  " + code)
            if question["kind"] == "noul":
                if description:
                    ids += enc_ids(tokenizer, ": ") + user_ids(tokenizer, description)
            elif question["kind"] == "score":
                ids += enc_ids(tokenizer, ": ") + user_ids(tokenizer, description)
            else:
                ids += enc_ids(tokenizer, ": ") + user_ids(tokenizer, key)
                if description and description != key:
                    ids += enc_ids(tokenizer, ": ") + user_ids(tokenizer, description)
            ids += enc_ids(tokenizer, "\n")
        return ids

    ids = enc_ids(tokenizer, f"{IM_START}user\n") + enc_ids(tokenizer, "State:\n")
    ids += user_ids(tokenizer, state_text(state))
    ids += enc_ids(tokenizer, "\n\n") + enc_ids(tokenizer, "Questions:\n")
    for question in question_defs:
        ids += block(question) + enc_ids(tokenizer, "\n")
    ids += enc_ids(tokenizer, f"{IM_END}\n{IM_START}assistant\n")
    slots = []
    for question in question_defs:
        line = user_ids(tokenizer, question["label"]) + enc_ids(tokenizer, ":")
        slots.append(len(ids) + len(line) - 1)
        ids += line + enc_ids(tokenizer, "\n")
    if len(ids) > MAX_REQUEST_TOKENS:
        raise RequestError(
            f"{len(ids)} tokens is over the model's {MAX_REQUEST_TOKENS}-token window; requests are "
            "never truncated"
        )
    return ids, slots


def find_runs(tokens: list, run: list) -> list:
    """Start positions of run in tokens."""
    length = len(run)
    return [start for start in range(len(tokens) - length + 1) if tokens[start:start + length] == run]


def find_marker_spans(tokenizer, ids: list, ordered: list) -> list:
    """(start, length, asset name) of every marker word run, in prompt order."""
    spans = []
    for index, name in enumerate(ordered):
        run = enc_ids(tokenizer, marker_word(index))
        starts = find_runs(ids, run)
        if not starts:
            raise RequestError(f"placeholder '{name}' was not found in the rendered prompt")
        spans += [(start, len(run), name) for start in starts]
    spans.sort()
    if not spans:
        raise RequestError("a decisional request needs at least one image mention")
    return spans


def substitute_image_groups(ids: list, slots: list, spans: list, group: tuple) -> tuple:
    """Replaces each marker run by the vision group; returns (ids, mention names, shifted slots)."""
    sent: list = []
    mentions: list = []
    previous = 0
    for start, length, name in spans:
        sent += ids[previous:start] + list(group)
        previous = start + length
        mentions.append(name)
    sent += ids[previous:]
    shifted = [
        slot + sum(len(group) - length for start, length, _ in spans if start + length <= slot)
        for slot in slots
    ]
    return sent, mentions, shifted


def expand_image_pads(ids: list, image_pad: int, ntok: list, slots: list) -> tuple:
    """Expands each one-token image pad into the N placeholder tokens the engine adds, shifting slots."""
    expanded: list = []
    pad_positions: list = []
    image_index = 0
    for index, token in enumerate(ids):
        if token == image_pad:
            if image_index >= len(ntok):
                raise ForwardError("more image placeholders than prepared images")
            pad_positions.append(index)
            expanded.extend([image_pad] * ntok[image_index])
            image_index += 1
        else:
            expanded.append(token)
    if image_index != len(ntok):
        raise ForwardError(f"{len(ntok)} images prepared for {image_index} image placeholders")
    shifted = [
        slot + sum(size - 1 for position, size in zip(pad_positions, ntok) if position < slot)
        for slot in slots
    ]
    if len(expanded) > MAX_REQUEST_TOKENS:
        raise RequestError(
            f"{len(expanded)} tokens with image slots is over the model's {MAX_REQUEST_TOKENS}-token "
            "window; requests are never truncated"
        )
    return expanded, shifted




def decode_base64(text: str) -> bytes:
    """The bytes of a base64 string; a data: URL prefix, whitespace and the URL-safe alphabet pass."""
    if not isinstance(text, str):
        raise RequestError("data_base64 must be a string")
    text = text.strip()
    if text.startswith("data:"):
        head, _, text = text.partition(",")
        if not head.endswith(";base64"):
            raise RequestError("a data: URL must be base64")
    text = "".join(text.split()).replace("-", "+").replace("_", "/")
    # WHY: the encoded-length pre-check rejects a huge payload before allocating its decoded copy.
    max_encoded = 4 * ((MAX_ASSET_BYTES + 2) // 3) + 4
    if len(text) > max_encoded:
        raise RequestError(f"data_base64 is over the {MAX_ASSET_BYTES}-byte asset limit")
    try:
        decoded = base64.b64decode(text + "=" * (-len(text) % 4), validate=True)
    except Exception as exc:
        raise RequestError(f"data_base64 is not valid base64: {exc}") from exc
    if len(decoded) > MAX_ASSET_BYTES:
        raise RequestError(f"asset data is over the {MAX_ASSET_BYTES}-byte limit")
    return decoded


def read_safe_asset_path(path, asset_roots) -> bytes:
    """Reads an image from a relative path that resolves inside one of the configured asset roots."""
    if not isinstance(path, str) or not path.strip():
        raise RequestError("an asset path must be a non-empty string")
    if path.startswith("/") or path.startswith("~") or "\\" in path:
        raise RequestError("an asset path must be relative and use '/' separators")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise RequestError("an asset path must not contain '.' or '..' components")
    candidate = Path(*parts)
    if not asset_roots:
        raise RequestError(
            "local asset paths are disabled: start the helper with --asset-root or send data_base64"
        )
    for root in asset_roots:
        try:
            full = (root / candidate).resolve()
            full.relative_to(root.resolve())
        except (OSError, ValueError):
            continue
        if full.is_file():
            if full.stat().st_size > MAX_ASSET_BYTES:
                raise RequestError(f"asset file is over the {MAX_ASSET_BYTES}-byte limit")
            return full.read_bytes()
    raise RequestError("asset path is outside the configured asset roots or is not a readable file")


def load_asset_bytes(asset, asset_roots) -> bytes:
    """The asset's image bytes from base64 or from a path inside a configured asset root."""
    if not isinstance(asset, dict):
        raise RequestError("an asset must be an object with data_base64 or path")
    kind = asset.get("type", "image")
    if kind != "image":
        raise RequestError(f"unsupported asset type {kind!r}; only image assets are served")
    if asset.get("data_base64") is not None:
        return decode_base64(asset["data_base64"])
    if asset.get("path") is not None:
        return read_safe_asset_path(asset["path"], asset_roots)
    raise RequestError("an image asset needs data_base64 or path")


def orientation_of(image) -> int:
    """The EXIF orientation still to apply; TIFF readers turn the image themselves."""
    from PIL import Image

    if image.format == "TIFF":
        return 1
    if image.format == "PNG":
        raw = image.info.get("exif")
        if not raw:
            return 1
        exif = Image.Exif()
        exif.load(raw)
        value = exif.get(ORIENTATION_TAG, 1)
    else:
        value = image.getexif().get(ORIENTATION_TAG, 1)
    return value if value in TURNS else 1


def fitted_size(size: tuple, long_side: int) -> tuple:
    """The size Image.thumbnail((long_side, long_side)) gives an image of size, never enlarging."""
    width, height = size
    if width <= long_side and height <= long_side:
        return size
    aspect = width / height
    x = y = long_side
    if x / y >= aspect:
        x = max(min(math.floor(y * aspect), math.ceil(y * aspect), key=lambda n: abs(aspect - n / y)), 1)
    else:
        y = max(min(math.floor(x / aspect), math.ceil(x / aspect),
                    key=lambda n: 0 if n == 0 else abs(aspect - x / n)), 1)
    return x, y


def to_rgb(image):
    """8-bit RGB: 16-bit and float modes scaled by their range, transparency composited on white."""
    import numpy as np
    from PIL import Image

    if image.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I"):
        values = np.asarray(image).astype(np.uint32)
        values = (values * 255 + 32767) // 65535
        image = Image.fromarray(np.minimum(values, 255).astype(np.uint8), "L")
    elif image.mode == "F":
        values = np.asarray(image, dtype=np.float32) * np.float32(255)
        image = Image.fromarray(np.clip(np.rint(values), 0, 255).astype(np.uint8), "L")
    if image.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(base, rgba).convert("RGB")
    return image.convert("RGB")


def prepare_pixels(image, long_side: int):
    """EXIF-upright 8-bit RGB shrunk to long_side on its long side, LANCZOS, never enlarged."""
    from PIL import Image

    orientation = orientation_of(image)
    sideways = orientation in SIDEWAYS
    width, height = image.size
    upright = (height, width) if sideways else (width, height)
    target = fitted_size(upright, long_side)
    before_turning = (target[1], target[0]) if sideways else target
    if (
        image.mode in ("RGB", "L")
        and "transparency" not in image.info
        and before_turning != image.size
    ):
        if image.format == "JPEG":
            image.draft(None, before_turning)
        image = image.resize(before_turning, Image.Resampling.LANCZOS)
    image = to_rgb(image)
    if orientation in TURNS:
        image = image.transpose(getattr(Image.Transpose, TURNS[orientation]))
    if image.size != target:
        image = image.resize(target, Image.Resampling.LANCZOS)
    return image


def prepare_asset_image(asset, asset_roots, long_side: int):
    """The asset as the model reads it: decoded, turned upright and shrunk to long_side."""
    from PIL import Image

    data = load_asset_bytes(asset, asset_roots)
    try:
        with Image.open(io.BytesIO(data), formats=RASTER_FORMATS) as image:
            prepared = prepare_pixels(image, long_side)
            return prepared.copy() if prepared is image else prepared
    except RequestError:
        raise
    except Exception as exc:
        raise RequestError(f"cannot decode an image asset: {exc}") from exc




def softmax(logits) -> list:
    """Numerically stable softmax over one question's option logits."""
    if not logits:
        raise ForwardError("a question produced no option logits")
    values = [float(value) for value in logits]
    if not all(math.isfinite(value) for value in values):
        raise ForwardError("option logits contain a NaN or infinite value")
    top = max(values)
    exps = [math.exp(value - top) for value in values]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0:
        raise ForwardError("option logits do not normalise to a finite distribution")
    return [value / total for value in exps]


def expected_level(probabilities) -> float:
    """The expected level of a score distribution over levels 0..n-1."""
    return sum(index * probability for index, probability in enumerate(probabilities))


def choice_confidence(probabilities) -> float:
    """How far the top option stands above a uniform guess, floored at 0 and capped at 1."""
    count = len(probabilities)
    return 1.0 if count == 1 else min(1.0, max(0.0, (count * max(probabilities) - 1) / (count - 1)))


def score_confidence(probabilities) -> float:
    """One minus the spread around the top level, relative to a uniform distribution's."""
    count = len(probabilities)
    if count == 1:
        return 1.0
    top = max(range(count), key=lambda index: probabilities[index])
    spread = sum(probability * abs(index - top) for index, probability in enumerate(probabilities))
    uniform = sum(abs(index - (count - 1) / 2) for index in range(count)) / count
    return max(0.0, 1 - spread / uniform)


def normalize_policy(policy) -> dict:
    """The calibrated review thresholds, per question type; every value is a probability in [0, 1]."""
    merged = {
        "noul": dict(DEFAULT_POLICY["noul"]),
        "score": dict(DEFAULT_POLICY["score"]),
        "choice": dict(DEFAULT_POLICY["choice"]),
    }
    if policy is None:
        return merged
    if not isinstance(policy, dict):
        raise RequestError("policy must be an object")
    for kind in merged:
        override = policy.get(kind)
        if override is None:
            continue
        if not isinstance(override, dict):
            raise RequestError(f"policy.{kind} must be an object")
        for key, value in override.items():
            if key not in merged[kind]:
                raise RequestError(f"policy.{kind}.{key} is not a known threshold")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RequestError(f"policy.{kind}.{key} must be a number")
            if not 0.0 <= float(value) <= 1.0:
                raise RequestError(f"policy.{kind}.{key} must be in [0, 1]")
            merged[kind][key] = float(value)
    if merged["noul"]["low"] > merged["noul"]["high"]:
        raise RequestError("policy.noul.low must not exceed policy.noul.high")
    return merged


def route_noul(probability_yes: float, policy: dict) -> dict:
    """A noul answer inside [low, high] is unresolved and routes to the user review band."""
    low = policy["noul"]["low"]
    high = policy["noul"]["high"]
    unresolved = low <= probability_yes <= high
    return {
        "kind": "noul",
        "route": "review" if unresolved else "accept",
        "unresolved": unresolved,
        "confidence": probability_yes,
        "threshold": {"low": low, "high": high},
        "reason": "noul_review_band" if unresolved else "noul_confident",
    }


def route_confidence(kind: str, confidence: float, policy: dict) -> dict:
    """A score or choice answer under its type's minimum confidence routes to user review."""
    minimum = policy[kind]["min_confidence"]
    review = confidence < minimum
    return {
        "kind": kind,
        "route": "review" if review else "accept",
        "unresolved": review,
        "confidence": confidence,
        "threshold": {"min_confidence": minimum},
        "reason": f"{kind}_below_min_confidence" if review else f"{kind}_confident",
    }


def answer_for(question: dict, probabilities: list, policy: dict) -> tuple:
    """The System One answer and its calibrated route for one question's option probabilities."""
    kind = question["kind"]
    keys = question["options"]
    if not all(math.isfinite(float(value)) for value in probabilities):
        raise ForwardError(f"question '{question['id']}' produced a non-finite probability")
    total = sum(probabilities)
    if total <= 0:
        raise ForwardError(f"question '{question['id']}' produced no probability mass")
    normalized = [value / total for value in probabilities]
    if kind == "noul":
        answer = {"type": "noul", "noul": normalized[1]}
        return answer, route_noul(normalized[1], policy)
    if kind == "score":
        confidence = score_confidence(normalized)
        answer = {
            "type": "score",
            "score": expected_level(normalized),
            "confidence": confidence,
            "legend": {str(level): text for level, text in enumerate(question["descriptions"])},
            "probabilities": {str(level): value for level, value in enumerate(normalized)},
        }
        return answer, route_confidence("score", confidence, policy)
    confidence = choice_confidence(normalized)
    best = max(range(len(keys)), key=lambda index: normalized[index])
    answer = {
        "type": "choice",
        "choice": keys[best],
        "confidence": confidence,
        "probabilities": {key: value for key, value in zip(keys, normalized)},
    }
    return answer, route_confidence("choice", confidence, policy)


def readout(question_defs: list, rows: list, cls_ids: list, policy: dict) -> tuple:
    """Per question: softmax over option logits (max over each code's spellings), answers and routes."""
    if len(rows) != len(question_defs):
        raise ForwardError(f"{len(rows)} slot rows for {len(question_defs)} questions")
    column = {int(token): index for index, token in enumerate(cls_ids)}
    answers: dict = {}
    distributions: dict = {}
    routes: dict = {}
    for question, row in zip(question_defs, rows):
        logits = []
        for group in question["groups"]:
            columns = []
            for token in group:
                if int(token) not in column:
                    raise ForwardError(
                        f"question '{question['id']}' option code is not a classifier token"
                    )
                columns.append(column[int(token)])
            logits.append(max(row[index] for index in columns))
        probabilities = softmax(logits)
        answer, route = answer_for(question, probabilities, policy)
        answers[question["id"]] = answer
        routes[question["id"]] = route
        total = sum(probabilities)
        distributions[question["id"]] = {
            key: value / total for key, value in zip(question["options"], probabilities)
        }
    return answers, distributions, routes




def _as_numpy(value):
    import numpy as np

    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


class DecideRuntime:
    """Owns the MLX Q8 model, the tokenizer/processor and the classifier head rows of one process."""

    def __init__(self, model_dir: Path, bits: int, asset_roots: list):
        self.model_dir = Path(model_dir)
        self.bits = int(bits)
        self.asset_roots = list(asset_roots)
        self.tokenizer = None
        self.processor = None
        self.image_processor = None
        self.table = None
        self.cls_ids = []
        self.cls_rows = None
        self.vision_ids = ()
        self.model = None
        self.mx = None
        self.nn = None
        self.mlx_load = None
        self.tree_flatten = None
        self.resident = False
        self.weights_mb = 0.0
        self.peak_metal_mb = 0.0
        self.load_s = 0.0
        self.quant_s = 0.0
        self.requests = 0
        self.last_latency_ms = 0.0
        self.last_input_tokens = 0
        self.output_tokens_total = 0

    def load_frontend(self) -> None:
        """Loads the tokenizer/processor and classifier table; refuses without MLX.

        The processor is built before mlx_vlm is imported: loading mlx first shifts image
        normalization by 1 ulp, which the bf16 vision tower turns into logit drift.
        """
        try:
            from transformers import AutoProcessor, AutoTokenizer
        except Exception as exc:
            raise RuntimeUnavailable(f"transformers is required for {MODEL_ID}: {exc}") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.processor = AutoProcessor.from_pretrained(str(self.model_dir))
        self.image_processor = self.processor.image_processor
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from mlx.utils import tree_flatten
            from mlx_vlm import load as mlx_load
        except Exception as exc:
            raise RuntimeUnavailable(
                f"MLX runtime is unavailable for {MODEL_ID} (needs mlx, mlx-vlm, transformers): {exc}"
            ) from exc
        self.mx = mx
        self.nn = nn
        self.mlx_load = mlx_load
        self.tree_flatten = tree_flatten
        self.table = CodeTable(self.tokenizer)
        self.cls_ids = classifier_ids(self.tokenizer)
        if not self.cls_ids:
            raise RuntimeUnavailable("the tokenizer exposes no single-token classifier ids")
        vision = self.tokenizer.convert_tokens_to_ids(list(VISION_TOKENS))
        if any(value is None for value in vision):
            raise RuntimeUnavailable("the tokenizer lacks the vision placeholder tokens")
        self.vision_ids = tuple(int(value) for value in vision)

    def load_model(self) -> None:
        """Loads the weights, quantizes the linear layers to Q8 (group 64), computes the head rows."""
        if self.resident:
            return
        mx = self.mx
        nn = self.nn
        started = time.perf_counter()
        model, _ = self.mlx_load(str(self.model_dir))
        self.load_s = time.perf_counter() - started
        started = time.perf_counter()
        if self.bits:
            def quantizable(path, module):
                if isinstance(module, nn.Linear):
                    if path.endswith("lm_head") or "embed_tokens" in path:
                        return False
                    return module.weight.shape[-1] % QUANT_GROUP_SIZE == 0
                return False

            nn.quantize(
                model,
                group_size=QUANT_GROUP_SIZE,
                bits=int(self.bits),
                class_predicate=quantizable,
            )
        mx.eval(model.parameters())
        self.quant_s = time.perf_counter() - started
        rows = model.language_model.model.embed_tokens.weight[mx.array(self.cls_ids)]
        rows = rows.astype(mx.float32)
        mx.eval(rows)
        self.cls_rows = _as_numpy(rows)
        self.weights_mb = sum(value.nbytes for _, value in self.tree_flatten(model.parameters())) / 1e6
        self.model = model
        self.resident = True
        mx.reset_peak_memory()

    def unload_model(self) -> float:
        """Releases the MLX weights and clears the Metal cache; returns the freed MB."""
        if self.model is None:
            self.resident = False
            return 0.0
        freed = self.weights_mb
        self.model = None
        self.cls_rows = None
        self.resident = False
        self.weights_mb = 0.0
        gc.collect()
        if self.mx is not None:
            self.mx.clear_cache()
        return freed

    def forward(self, ids: list, pixel_values, grid, slots: list) -> list:
        """One multimodal forward pass; returns the classifier logits rows at the question slots."""
        mx = self.mx
        ids_mx = mx.array([ids])
        pixels_mx = mx.array(_as_numpy(pixel_values).astype("float32"))
        grid_mx = mx.array(_as_numpy(grid))
        feats = self.model.get_input_embeddings(
            ids_mx, pixel_values=pixels_mx, image_grid_thw=grid_mx
        )
        hidden = self.model.language_model.model(
            ids_mx, inputs_embeds=feats.inputs_embeds, position_ids=feats.position_ids
        )
        mx.eval(hidden)
        slots_h = hidden[0][mx.array(slots)]
        mx.eval(slots_h)
        hidden_np = _as_numpy(slots_h.astype(mx.float32))
        rows = hidden_np @ self.cls_rows.T
        return rows.astype("float32").tolist()


def prepare_inputs(runtime: DecideRuntime, request: dict, long_side: int) -> dict:
    """Renders the typed request, prepares the images and expands the image placeholder tokens."""
    marked_state, marked_questions, ordered = mark_request(request)
    question_defs = typed_questions(marked_questions, runtime.table)
    ids, slots = render_prompt(runtime.tokenizer, marked_state, question_defs)
    spans = find_marker_spans(runtime.tokenizer, ids, ordered)
    vision_start, image_pad, vision_end = runtime.vision_ids
    sent, mentions, slot_ids = substitute_image_groups(
        ids, slots, spans, (vision_start, image_pad, vision_end)
    )
    images = [
        prepare_asset_image(request["assets"][name], runtime.asset_roots, long_side)
        for name in mentions
    ]
    processed = runtime.image_processor(images=images, return_tensors="pt")
    pixel_values = processed["pixel_values"]
    grid = processed["image_grid_thw"]
    grid_rows = grid.tolist() if hasattr(grid, "tolist") else list(grid)
    merge = CONFIG_SPATIAL_MERGE * CONFIG_SPATIAL_MERGE
    ntok = [int(t) * int(h) * int(w) // merge for (t, h, w) in grid_rows]
    if len(ntok) != len(mentions):
        raise ForwardError(f"{len(ntok)} image grids for {len(mentions)} image mentions")
    expanded, slot_ids = expand_image_pads(sent, image_pad, ntok, slot_ids)
    image_tokens = sum(ntok)
    return {
        "ids": expanded,
        "slots": slot_ids,
        "pixel_values": pixel_values,
        "grid": grid,
        "question_defs": question_defs,
        "input_tokens": len(expanded),
        "image_tokens": image_tokens,
        "text_tokens": len(expanded) - image_tokens,
        "long_side": long_side,
    }


def resolve_long_side(payload: dict) -> tuple:
    """The thumbnail long side and fast flag: top-level wins over the request, default 512, fast 384."""
    request = payload.get("request")
    long_side = payload.get("long_side")
    fast = payload.get("fast")
    if long_side is None and isinstance(request, dict):
        long_side = request.get("long_side")
    if fast is None and isinstance(request, dict):
        fast = request.get("fast")
    fast_flag = bool(fast) if fast is not None else False
    if long_side is None:
        long_side = FAST_LONG_SIDE if fast_flag else DEFAULT_LONG_SIDE
    if isinstance(long_side, bool) or not isinstance(long_side, int):
        raise RequestError("long_side must be an integer")
    if not 64 <= long_side <= 2048:
        raise RequestError("long_side must be between 64 and 2048")
    return long_side, fast_flag


def infer(runtime: DecideRuntime, payload: dict, meta: dict) -> dict:
    """Runs one request end to end and returns the response object (never generates tokens)."""
    request = payload.get("request")
    if not isinstance(request, dict):
        raise RequestError("infer needs a 'request' object")
    if "state" not in request:
        raise RequestError("the request needs a 'state'")
    long_side, fast_flag = resolve_long_side(payload)
    policy = normalize_policy(payload.get("policy"))
    runtime.load_model()
    started = time.perf_counter()
    mx = runtime.mx
    mx.reset_peak_memory()
    prepared = None
    rows = None
    readout_ms = 0.0
    peak_metal_mb = 0.0
    try:
        prepared = prepare_inputs(runtime, request, long_side)
        rows = runtime.forward(
            prepared["ids"], prepared["pixel_values"], prepared["grid"], prepared["slots"]
        )
        readout_started = time.perf_counter()
        answers, distributions, routes = readout(
            prepared["question_defs"], rows, runtime.cls_ids, policy
        )
        readout_ms = (time.perf_counter() - readout_started) * 1000
        peak_metal_mb = mx.get_peak_memory() / 1e6
    finally:
        rows = None
        mx.clear_cache()
    latency_ms = (time.perf_counter() - started) * 1000
    runtime.requests += 1
    runtime.last_latency_ms = round(latency_ms, 1)
    runtime.last_input_tokens = int(prepared["input_tokens"])
    runtime.peak_metal_mb = round(max(runtime.peak_metal_mb, peak_metal_mb), 1)
    overall = "review" if any(route["route"] == "review" for route in routes.values()) else "accept"
    log_entry = {
        "decide": {
            "model": MODEL_ID,
            "checkpoint_commit": meta["checkpoint_commit"],
            "prompt_version": PROMPT_VERSION,
            "bits": runtime.bits,
            "long_side": long_side,
            "fast": fast_flag,
            "input_tokens": int(prepared["input_tokens"]),
            "image_tokens": int(prepared["image_tokens"]),
            "output_tokens": 0,
            "latency_ms": round(latency_ms, 1),
            "readout_ms": round(readout_ms, 1),
            "weights_mb": round(runtime.weights_mb, 1),
            "peak_metal_mb": runtime.peak_metal_mb,
            "route": overall,
            "routes": routes,
            "distributions": distributions,
        }
    }
    sys.stderr.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    sys.stderr.flush()
    return {
        "ok": True,
        "model": MODEL_ID,
        "checkpoint_commit": meta["checkpoint_commit"],
        "prompt_version": PROMPT_VERSION,
        "answers": answers,
        "distributions": distributions,
        "routes": routes,
        "route": overall,
        "usage": {
            "input_tokens": int(prepared["input_tokens"]),
            "output_tokens": 0,
            "image_tokens": int(prepared["image_tokens"]),
            "text_tokens": int(prepared["text_tokens"]),
        },
        "long_side": long_side,
        "fast": fast_flag,
        "latency_ms": round(latency_ms, 1),
        "readout_ms": round(readout_ms, 1),
        "weights_mb": round(runtime.weights_mb, 1),
        "peak_metal_mb": runtime.peak_metal_mb,
        "bits": runtime.bits,
        "policy": policy,
    }




def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle(runtime: DecideRuntime, line: str, meta: dict) -> tuple:
    """Dispatches one protocol line; returns (response, should_exit)."""
    try:
        payload = json.loads(line)
    except ValueError as exc:
        return {"ok": False, "code": "BAD_REQUEST", "error": f"invalid JSON: {exc}"}, False
    if not isinstance(payload, dict):
        return {"ok": False, "code": "BAD_REQUEST", "error": "a command must be a JSON object"}, False
    command = payload.get("cmd")
    if command == "ping":
        return {
            "ok": True,
            "pong": True,
            "protocol": PROTOCOL,
            "model": MODEL_ID,
            "checkpoint_commit": meta["checkpoint_commit"],
            "prompt_version": PROMPT_VERSION,
            "bits": runtime.bits,
            "pid": os.getpid(),
        }, False
    if command == "status":
        mx = runtime.mx
        return {
            "ok": True,
            "model": MODEL_ID,
            "checkpoint_commit": meta["checkpoint_commit"],
            "prompt_version": PROMPT_VERSION,
            "bits": runtime.bits,
            "resident": runtime.resident,
            "weights_mb": round(runtime.weights_mb, 1),
            "peak_metal_mb": runtime.peak_metal_mb,
            "active_metal_mb": round(mx.get_active_memory() / 1e6, 1) if mx is not None else 0.0,
            "requests": runtime.requests,
            "last_latency_ms": runtime.last_latency_ms,
            "last_input_tokens": runtime.last_input_tokens,
            "output_tokens_total": runtime.output_tokens_total,
            "model_dir": str(runtime.model_dir),
            "long_side_default": DEFAULT_LONG_SIDE,
            "fast_long_side": FAST_LONG_SIDE,
        }, False
    if command == "evict":
        freed = runtime.unload_model()
        return {
            "ok": True,
            "evicted": True,
            "resident": False,
            "freed_mb": round(freed, 1),
            "weights_mb": 0.0,
        }, False
    if command == "infer":
        try:
            return infer(runtime, payload, meta), False
        except RequestError as exc:
            return {"ok": False, "code": "BAD_REQUEST", "error": str(exc)}, False
        except RuntimeUnavailable as exc:
            return {"ok": False, "code": "MODEL_NOT_INSTALLED", "error": str(exc)}, False
        except ForwardError as exc:
            return {"ok": False, "code": "DECISION_FAILED", "error": str(exc)}, False
        except MemoryError as exc:
            runtime.unload_model()
            return {
                "ok": False,
                "code": "MODEL_NOT_INSTALLED",
                "error": f"MLX Metal allocation failed: {exc}",
            }, False
        except Exception as exc:
            return {
                "ok": False,
                "code": "DECISION_FAILED",
                "error": f"{type(exc).__name__}: {exc}",
            }, False
    if command == "shutdown":
        return {"ok": True, "shutdown": True}, True
    return {"ok": False, "code": "BAD_REQUEST", "error": f"unknown command {command!r}"}, False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="decide_worker.py",
        description="Resident MLX stdio helper for hindsight-ai/hs-decide-1-flash (checkpoint 1127).",
    )
    parser.add_argument("--model-dir", default="",
                        help="bundle directory (default: $BLAZINGTABLE_MODELS or "
                             "$HOME/.local/share/blazingtable/models under hs-decide-1-flash)")
    parser.add_argument("--bits", type=int, default=8, choices=(4, 8),
                        help="linear-layer quantization bits (default 8; embeddings and head stay bf16)")
    parser.add_argument("--asset-root", action="append", default=[],
                        help="directory asset paths may resolve inside (repeatable); base64 needs none")
    parser.add_argument("--verify-only", action="store_true",
                        help="verify the bundle manifest and exit without loading MLX")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    model_dir = Path(args.model_dir) if args.model_dir else default_model_dir()
    try:
        meta = verify_bundle(model_dir)
    except ModelIntegrityError as exc:
        emit({"ok": False, "code": "MODEL_NOT_INSTALLED", "error": str(exc)})
        return EXIT_MODEL_NOT_INSTALLED
    if args.verify_only:
        emit({"ok": True, "verified": True, **meta})
        return 0
    if args.bits not in (4, 8):
        emit({"ok": False, "code": "BAD_REQUEST", "error": "--bits must be 8 or 4"})
        return 2
    asset_roots = [Path(root) for root in args.asset_root]
    runtime = DecideRuntime(model_dir, args.bits, asset_roots)
    try:
        runtime.load_frontend()
        runtime.load_model()
    except (RuntimeUnavailable, ModelIntegrityError) as exc:
        emit({"ok": False, "code": "MODEL_NOT_INSTALLED", "error": str(exc)})
        return EXIT_MODEL_NOT_INSTALLED
    emit({
        "ok": True,
        "ready": True,
        "protocol": PROTOCOL,
        "model": MODEL_ID,
        "checkpoint_commit": meta["checkpoint_commit"],
        "prompt_version": PROMPT_VERSION,
        "bits": runtime.bits,
        "weights_mb": round(runtime.weights_mb, 1),
        "load_s": round(runtime.load_s, 3),
        "quantize_s": round(runtime.quant_s, 3),
        "model_dir": meta["model_dir"],
    })
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        response, should_exit = handle(runtime, line, meta)
        emit(response)
        if should_exit:
            break
    runtime.unload_model()
    return 0


if __name__ == "__main__":
    sys.exit(main())
