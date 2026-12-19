#!/usr/bin/env python3
"""Persistent Warm-AI Shoot Mode — residency contract (CI-safe: no weights).

Drives the shipped binary and asserts only externally observable behaviour:
  * `blazingtable agent --describe` publishes `ai.cache_status`, `ai.prewarm`
    and `ai.evict` with their accepted fields;
  * the residency budget (`--ai-cache-mb`) and idle TTL (`--ai-idle-sec`) are
    readable back through `ai.cache_status`, and malformed values are rejected
    with exit 2 rather than silently defaulted;
  * `ai.evict` / `ai.prewarm` answer with typed JSON-RPC errors on unknown
    fields, unknown model ids and malformed mask specs (strict JSON, exit 0);
  * `batch --json` and `render --log-json` embed the same `ai_cache` telemetry
    object (budget, idle TTL, hits/misses/loads, evictions, resident bytes, RSS)
    and the per-stage mask timing split.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

PASS, FAIL = 0, 0
CLI = str(btio.CLI)
GEN = str(btio.GEN)


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(cmd, timeout=180, env=None, stdin=None):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                       timeout=timeout, env=env, input=stdin)
    return p.returncode, p.stdout, p.stderr


class Session:
    """One live `blazingtable agent --serve` process over newline JSON-RPC."""

    def __init__(self, store: str, extra=(), env=None):
        self.proc = subprocess.Popen(
            [CLI, "agent", "--store", store, "--serve", *[str(x) for x in extra]],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env)
        self._id = 0

    def rpc(self, method: str, params=None, timeout=120):
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        # readline() blocks; the caller's overall test timeout bounds a hang.
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("agent --serve closed stdout: " + self.proc.stderr.read()[-300:])
        return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        return self.proc.stderr.read()


def err_type(resp: dict):
    return (resp.get("error") or {}).get("data", {}).get("type")


def test_describe_surface(tmp: Path) -> None:
    rc, out, err = run([CLI, "agent", "--describe"], timeout=60)
    doc = json.loads(out) if rc == 0 else {}
    methods = {m["method"]: m for m in doc.get("methods", [])}
    for name in ("ai.cache_status", "ai.prewarm", "ai.evict"):
        check(f"describe_lists_{name.replace('.', '_')}", name in methods,
              f"rc={rc} {err[-120:]}")
    if "ai.prewarm" in methods:
        fields = methods["ai.prewarm"]["fields"]
        check("ai_prewarm_fields",
              set(fields) == {"doc", "models", "masks"}
              and fields["models"]["type"] == "array"
              and fields["masks"]["type"] == "array", json.dumps(fields)[:200])
    if "ai.evict" in methods:
        fields = methods["ai.evict"]["fields"]
        check("ai_evict_fields", set(fields) == {"doc", "model"}, json.dumps(fields)[:120])
    if "ai.cache_status" in methods:
        check("ai_cache_status_fields",
              set(methods["ai.cache_status"]["fields"]) == {"doc"},
              json.dumps(methods["ai.cache_status"]["fields"]))


def test_limits_surface(tmp: Path) -> None:
    store = str(tmp / "limits_store")
    rc, out, err = run([CLI, "agent", "--store", store, "--rpc",
                        '{"jsonrpc":"2.0","id":1,"method":"ai.cache_status","params":{}}'], timeout=60)
    doc = json.loads(out) if rc == 0 else {}
    cache = (doc.get("result") or {}).get("ai_cache") or {}
    check("default_budget_and_idle",
          rc == 0 and cache.get("budget_mb") == 2048 and cache.get("idle_sec") == 600,
          f"budget={cache.get('budget_mb')} idle={cache.get('idle_sec')} rc={rc}")
    check("default_cache_empty",
          cache.get("resident_models") == 0 and cache.get("loads") == 0
          and cache.get("hits") == 0 and cache.get("evictions") == 0,
          json.dumps(cache)[:200])
    check("rss_reported", cache.get("rss_mb", 0) > 0 and cache.get("peak_rss_mb", 0) > 0,
          f"rss={cache.get('rss_mb')} peak={cache.get('peak_rss_mb')}")
    check("over_budget_false_when_empty", cache.get("over_budget") is False)
    check("byte_budget_derived", cache.get("budget_bytes") == 2048 * 1024 * 1024)

    rc, out, err = run([CLI, "agent", "--store", store,
                        "--ai-cache-mb", "512", "--ai-idle-sec", "7",
                        "--rpc", '{"jsonrpc":"2.0","id":1,"method":"ai.cache_status","params":{}}'],
                       timeout=60)
    cache = ((json.loads(out) if rc == 0 else {}).get("result") or {}).get("ai_cache") or {}
    check("flags_override_budget_and_idle",
          rc == 0 and cache.get("budget_mb") == 512 and cache.get("idle_sec") == 7
          and cache.get("budget_bytes") == 512 * 1024 * 1024,
          f"budget={cache.get('budget_mb')} idle={cache.get('idle_sec')}")

    rc, out, err = run([CLI, "agent", "--store", store, "--ai-cache-mb", "0",
                        "--rpc", '{"jsonrpc":"2.0","id":1,"method":"ai.cache_status","params":{}}'],
                       timeout=60)
    cache = ((json.loads(out) if rc == 0 else {}).get("result") or {}).get("ai_cache") or {}
    check("zero_budget_is_accepted", rc == 0 and cache.get("budget_mb") == 0, f"rc={rc}")

    for flag, value in (("--ai-cache-mb", "-1"), ("--ai-idle-sec", "abc"),
                        ("--ai-cache-mb", "1.5"), ("--ai-idle-sec", "")):
        rc, out, err = run([CLI, "agent", "--store", store, flag, value, "--describe"], timeout=60)
        check(f"agent_rejects_{flag.strip('-')}_{value or 'empty'}",
              rc == 2 and out.strip() == "", f"rc={rc} {err[-120:]}")

    for flag, value in (("--ai-cache-mb", "-3"), ("--ai-idle-sec", "xyz")):
        dng = tmp / "flagcheck.dng"
        if not dng.exists():
            btio.run_plain([GEN, dng, "160", "120"])
        rc, out, err = run([CLI, "render", dng, tmp / "flag.png", flag, value, "--overwrite"], timeout=60)
        check(f"render_rejects_{flag.strip('-')}", rc == 2, f"rc={rc} {err[-120:]}")
        outs = tmp / "flagbatch_out"
        outs.mkdir(exist_ok=True)
        rc, out, err = run([CLI, "batch", dng, outs, flag, value, "--json"], timeout=60)
        check(f"batch_rejects_{flag.strip('-')}", rc == 2, f"rc={rc} {err[-120:]}")


def test_rpc_error_envelopes(tmp: Path) -> None:
    store = str(tmp / "rpc_store")
    empty_models = tmp / "rpc_nomodels"
    empty_models.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["BLAZINGTABLE_MODELS"] = str(empty_models)
    s = Session(store, extra=("--ai-cache-mb", "256", "--ai-idle-sec", "11"), env=env)
    try:
        r = s.rpc("ai.cache_status", {})
        cache = (r.get("result") or {}).get("ai_cache") or {}
        check("session_cache_status", cache.get("budget_mb") == 256 and cache.get("idle_sec") == 11,
              json.dumps(r)[:200])

        r = s.rpc("ai.evict", {})
        res = r.get("result") or {}
        check("evict_all_empty_cache",
              res.get("evicted") == 0 and res.get("model") == "" and "ai_cache" in res,
              json.dumps(r)[:200])

        r = s.rpc("ai.evict", {"model": "ansel_raw_denoise"})
        res = r.get("result") or {}
        check("evict_named_model_echo", res.get("evicted") == 0
              and res.get("model") == "ansel_raw_denoise", json.dumps(r)[:200])

        r = s.rpc("ai.evict", {"bogus_field": 1})
        check("evict_unknown_field_typed", err_type(r) == "UNKNOWN_FIELD", json.dumps(r)[:200])

        r = s.rpc("ai.evict", {"model": 17})
        check("evict_bad_type_typed", err_type(r) == "INVALID_PARAM", json.dumps(r)[:200])

        r = s.rpc("ai.prewarm", {"doc": "missing_doc"})
        check("prewarm_missing_doc_typed", err_type(r) == "DOC_NOT_FOUND", json.dumps(r)[:200])

        r = s.rpc("ai.prewarm", {"models": ["not_a_model"]})
        check("prewarm_unknown_model_typed", err_type(r) == "INVALID_PARAM", json.dumps(r)[:200])

        r = s.rpc("ai.prewarm", {"models": "ansel_raw_denoise"})
        check("prewarm_models_must_be_array", err_type(r) == "INVALID_PARAM", json.dumps(r)[:200])

        r = s.rpc("ai.prewarm", {"masks": [{"mode": "not_a_mode"}]})
        check("prewarm_unknown_mask_mode_typed", err_type(r) == "INVALID_PARAM", json.dumps(r)[:200])

        r = s.rpc("ai.prewarm", {"masks": [{"prompt": "x"}]})
        check("prewarm_mask_needs_mode", err_type(r) == "INVALID_PARAM", json.dumps(r)[:200])

        r = s.rpc("ai.cache_status", {"nope": True})
        check("cache_status_unknown_field_typed", err_type(r) == "UNKNOWN_FIELD", json.dumps(r)[:200])

        for name, params in (("model", {"models": ["ansel_raw_denoise"]}),
                             ("mask", {"masks": [{"mode": "subject"}]})):
            r = s.rpc("ai.prewarm", params)
            check(f"prewarm_missing_{name}_fails_loudly",
                  err_type(r) == "MODEL_NOT_INSTALLED" and "[MODEL_NOT_INSTALLED]" in json.dumps(r),
                  json.dumps(r)[:300])

        dng = tmp / "prewarm_doc.dng"
        btio.run_plain([GEN, dng, "160", "120"])
        r = s.rpc("doc.open", {"doc": "prewarm_doc", "path": str(dng)})
        check("prewarm_doc_open", "error" not in r, json.dumps(r)[:200])
        r = s.rpc("grade.apply", {"doc": "prewarm_doc", "expect_head": "*",
                                  "ops": [{"op": "ai_raw_denoise"}]})
        check("prewarm_doc_grade", "error" not in r, json.dumps(r)[:200])
        r = s.rpc("ai.prewarm", {"doc": "prewarm_doc"})
        check("prewarm_doc_missing_model_fails_loudly",
              err_type(r) == "MODEL_NOT_INSTALLED" and "[MODEL_NOT_INSTALLED]" in json.dumps(r),
              json.dumps(r)[:300])
        r = s.rpc("ai.prewarm", {"doc": 17})
        check("prewarm_doc_must_be_string", err_type(r) == "INVALID_PARAM", json.dumps(r)[:200])
        r = s.rpc("ai.cache_status", {})
        cache = (r.get("result") or {}).get("ai_cache") or {}
        check("session_survives_missing_prewarm", cache.get("resident_models") == 0,
              json.dumps(r)[:200])
    finally:
        err = s.close()
        check("session_clean_exit", s.proc.returncode == 0, f"rc={s.proc.returncode} {err[-200:]}")


def test_cli_telemetry(tmp: Path) -> None:
    dng = tmp / "telemetry.dng"
    btio.run_plain([GEN, dng, "320", "240"])

    rc, out, err = run([CLI, "render", dng, tmp / "telemetry.png", "--bpp", "16", "--overwrite",
                        "--ai-cache-mb", "768", "--ai-idle-sec", "33", "--log-json"], timeout=180)
    doc = json.loads(out) if rc == 0 else {}
    cache = doc.get("ai_cache") or {}
    check("render_log_json_has_ai_cache",
          rc == 0 and cache.get("budget_mb") == 768 and cache.get("idle_sec") == 33,
          f"rc={rc} {json.dumps(cache)[:200]}")
    check("render_log_json_ai_stage_split",
          all(k in (doc.get("ai") or {})
              for k in ("mask_image_encoder_ms", "mask_prompt_ms", "mask_birefnet_ms")),
          json.dumps(doc.get("ai"))[:200])
    check("render_log_json_non_ai_leaves_cache_cold",
          cache.get("loads") == 0 and cache.get("resident_models") == 0)

    outdir = tmp / "telemetry_batch"
    outdir.mkdir()
    rc, out, err = run([CLI, "batch", dng, outdir, "--parallel", "1",
                        "--ai-cache-mb", "640", "--ai-idle-sec", "44", "--json"], timeout=180)
    doc = json.loads(out) if rc == 0 else {}
    cache = doc.get("ai_cache") or {}
    check("batch_json_has_ai_cache",
          rc == 0 and cache.get("budget_mb") == 640 and cache.get("idle_sec") == 44,
          f"rc={rc} {json.dumps(cache)[:200]}")
    check("batch_json_ai_cache_has_required_fields",
          all(k in cache for k in ("hits", "misses", "loads", "evictions", "evictions_lru",
                                   "evictions_idle", "evictions_explicit", "resident_models",
                                   "resident_bytes", "load_ms_total", "rss_mb", "peak_rss_mb")),
          json.dumps(sorted(cache))[:200])
    check("batch_parallel_json_has_ai_cache",
          run([CLI, "batch", dng, outdir, "--parallel", "2", "--json"], timeout=180)[1]
          .count('"ai_cache"') == 1)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bt_p16_warm_") as td:
        tmp = Path(td)
        test_describe_surface(tmp)
        test_limits_surface(tmp)
        test_rpc_error_envelopes(tmp)
        test_cli_telemetry(tmp)
    print(f"P16_WARM_AI pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
