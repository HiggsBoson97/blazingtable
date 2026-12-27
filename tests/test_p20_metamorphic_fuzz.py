#!/usr/bin/env python3
"""P20 Track A1 — deterministic seeded 1,000-graph metamorphic property fuzzer.

Drives the shipped blazingtable binary only (no CoreML weights, no pixels
rendered) and fuzzes the declarative grade contract through the Studio Kernel
(blazingtable agent --rpc-file -, one kernel session, one JSON-RPC request per
line):

  * 1,000 pseudo-random graphs built from the engine's OWN "schema ops" catalog
    (op pool + parameter synthesis come from the published catalog, never a
    hand-written table), each validated by grade.validate:
      - canonical graph hash determinism (same graph -> same hash, twice),
      - JSON key-order invariance (reversed object key order -> same hash),
      - negative-zero folding (0.0 and -0.0 hash identically),
      - disabled-op invariance (adding a disabled op keeps the graph valid,
        operable and .btgrade-lossless, adds one node and changes the record),
      - identity-op invariance (an identity exposure layer keeps the graph
        valid/operable/lossless and is recorded, not dropped),
      - layer-order sensitivity (reversing a multi-op graph changes the hash),
      - every graph lowers to the Metal pipeline and is .btgrade-lossless.
  * the .btgrade round trip on a sample of the fuzzed graphs: grade.apply ->
    grade.export -> grade.import -> grade.validate must reproduce ONE graph hash.
  * negative boundary fuzzing of the strict CLI numeric parsers:
    "cache evict --budget-mb" (nan/inf/-inf/-1/0/10abc/""/1e400/0x10/1e300), every
    "batch" numeric flag (--parallel/--width/--height/--vp/--quality/--bpp/
    --budget-mb/--ai-cache-mb/--ai-idle-sec), "cache precompute --width" and
    "match" (--skin-weight/--max-dim/--iters) must exit 2 with a diagnostic,
    never silently defaulting.
  * blazingtable match never reports ok=true with an empty ops array, and the
    ops it does emit validate against the grade contract.
  * .btcache budget env tokens: malformed and negative values are rejected
    loudly and keep the configured default; a valid MiB token is honored, and an
    omitted one keeps the documented default.

Deterministic: one fixed seed, a fixed iteration count and a fixed request
order, so the same binary always fuzzes the same 1,000 graphs.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

CLI = str(btio.CLI)
SEED = 20260220
GRAPH_COUNT = 1000
ROUND_TRIP_SAMPLES = 24
MIN_OP_POOL = 40
DEFAULT_CACHE_BYTES = 10 * 1024 * 1024 * 1024  # feature_cache.h FeatureCacheOptions

PASS = 0
FAIL = 0
T0 = time.perf_counter()


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


def elapsed() -> float:
    return time.perf_counter() - T0


class Kernel:
    """One blazingtable agent --rpc-file - session: one request per line."""

    def __init__(self, store: Path, stderr_path: Path):
        self._err = open(stderr_path, "w")
        self._proc = subprocess.Popen(
            [CLI, "agent", "--store", str(store), "--rpc-file", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err, text=True)
        self._id = 0

    def call(self, method: str, params: dict) -> dict:
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}
        self._proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line.strip():
            raise RuntimeError(f"kernel closed stdout during {method}")
        return json.loads(line)

    def result(self, method: str, params: dict) -> dict:
        resp = self.call(method, params)
        if "error" in resp:
            raise RuntimeError(f"{method}: {resp['error']['message']}")
        return resp["result"]

    def close(self) -> None:
        try:
            self._proc.stdin.close()
        except Exception:  # noqa: BLE001 - best effort teardown
            pass
        self._proc.wait(timeout=60)
        self._err.close()


def run_cli(argv: list[str], env: dict | None = None, timeout: int = 120):
    p = subprocess.run([CLI, *argv], capture_output=True, text=True, env=env, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


class ParamSynth:
    """Per-op parameter synthesizer derived from "blazingtable schema ops"."""

    def __init__(self, rng: random.Random, required_extra: frozenset[str] = frozenset()):
        self.rng = rng
        # WHY: an allowed string value that the published mask contract says needs
        # WHY: another field (ai_mask mode 'text' needs prompt, 'exemplar' needs box)
        # WHY: can never be synthesized on its own, so those values stay out of the fuzz.
        self.required_extra = required_extra

    def params(self, spec: dict, perturb: bool) -> dict | None:
        out: dict = {}
        for key, meta in (spec.get("params") or {}).items():
            if meta.get("alias_of") or meta.get("optional"):
                continue  # aliases collide with their target; optionals stay omitted
            kind = meta.get("type", "number")
            if "allowed" in meta:
                choices = [v for v in meta["allowed"] if v not in self.required_extra]
                out[key] = self.rng.choice(choices or meta["allowed"])
                continue
            if "enum" in meta:
                out[key] = self.rng.choice(meta["enum"])
                continue
            if kind == "boolean":
                out[key] = bool(meta.get("default", False))
                continue
            count = meta.get("count")
            if kind == "integer":
                base = int(meta.get("default", 0))
                out[key] = [base] * count if count else base
                continue
            if kind == "number":
                base = float(meta.get("default", 0))
                value = base
                # WHY: the catalog publishes no min/max, so fuzzing stays near the
                # WHY: published default and leaves -1/0/1 (range boundaries) untouched.
                if perturb and base not in (0.0, 1.0, -1.0):
                    value = round(base * (1.0 + self.rng.uniform(-0.1, 0.1)), 6)
                out[key] = [value] * count if count else value
                continue
            if kind == "string" and isinstance(meta.get("default"), str):
                out[key] = meta["default"]
                continue
            return None  # points/spots/required free-form string: not synthesizable
        return out

    def mask(self) -> dict:
        return {"shapes": [{
            "type": "ellipse",
            "cx": round(self.rng.uniform(0.2, 0.8), 4),
            "cy": round(self.rng.uniform(0.2, 0.8), 4),
            "rx": round(self.rng.uniform(0.05, 0.4), 4),
            "ry": round(self.rng.uniform(0.05, 0.4), 4),
            "feather": 0.1,
            "opacity": 100.0,
            "state": 3,
        }]}


def discover_pool(kernel: Kernel, schema: dict, synth: ParamSynth) -> dict:
    """Probes each catalog op's defaults and records which metamorphisms hold.

    Returns {op: {mask, perturb, multi}} for the ops whose default graph the
    engine accepts, lowers and can round-trip through .btgrade.
    """
    pool: dict = {}
    for name in sorted(schema):
        spec = schema[name]
        params = synth.params(spec, perturb=False)
        if params is None:
            continue
        resp = kernel.call("grade.validate", {"doc": "fuzz", "ops": [{"op": name, "params": params}]})
        if "error" in resp:
            continue
        res = resp["result"]
        if not (res["valid"] and res["operable"] and res["grade_lossless"] and res["errors"] == []):
            continue
        flags = {"mask": False, "perturb": False, "multi": bool(spec.get("multi_instance"))}
        perturbed = synth.params(spec, perturb=True)
        if perturbed is not None:
            r2 = kernel.call("grade.validate", {"doc": "fuzz", "ops": [{"op": name, "params": perturbed}]})
            if "error" not in r2 and r2["result"]["valid"] and r2["result"]["operable"] \
                    and r2["result"]["grade_lossless"]:
                flags["perturb"] = True
        if spec.get("mask"):
            r3 = kernel.call("grade.validate",
                             {"doc": "fuzz", "ops": [{"op": name, "params": params, "mask": synth.mask()}]})
            if "error" not in r3 and r3["result"]["valid"] and r3["result"]["operable"] \
                    and r3["result"]["grade_lossless"]:
                flags["mask"] = True
        pool[name] = flags
    return pool


def make_graph(rng: random.Random, schema: dict, pool: dict, synth: ParamSynth) -> dict:
    """One random declarative graph: 1..4 unique (op, instance) nodes."""
    names = sorted(pool)
    count = 1 + rng.randrange(4)
    used: set[tuple[str, int]] = set()
    ops: list[dict] = []
    for _ in range(count):
        name = rng.choice(names)
        flags = pool[name]
        instance = rng.randrange(4) if flags["multi"] else 0
        if (name, instance) in used:
            continue
        used.add((name, instance))
        params = synth.params(schema[name], perturb=bool(flags["perturb"]) and rng.random() < 0.5)
        if params is None:
            continue
        node = {"op": name, "instance": instance, "params": params}
        if rng.random() < 0.15:
            node["enabled"] = False
        if flags["mask"] and rng.random() < 0.25:
            node["mask"] = synth.mask()
        ops.append(node)
    if not ops:
        ops.append({"op": "exposure", "instance": 0, "params": {"exposure": 0.0, "black": 0.0}})
    return {"ops": ops}


def reverse_keys(obj):
    """Deterministic key-order permutation: reverses every JSON object's keys."""
    if isinstance(obj, dict):
        return {k: reverse_keys(obj[k]) for k in reversed(list(obj.keys()))}
    if isinstance(obj, list):
        return [reverse_keys(v) for v in obj]
    return obj


def negate_zeros(obj):
    """Replaces every zero float value with -0.0 (the negative-zero fold)."""
    if isinstance(obj, dict):
        return {k: negate_zeros(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [negate_zeros(v) for v in obj]
    if isinstance(obj, float) and obj == 0.0:
        return -0.0
    return obj


def used_instances(ops: list[dict], op: str) -> set[int]:
    return {int(n.get("instance", 0)) for n in ops if n.get("op") == op}


def free_instance(ops: list[dict], op: str) -> int:
    used = used_instances(ops, op)
    for i in range(0, 64):
        if i not in used:
            return i
    return 64


ZERO_NODES = [
    ("exposure", {"exposure": 0.0, "black": 0.0}),
    ("toneequal", {"ev": [0.0] * 9}),
    ("curves", {"luma": [0.0] * 9}),
    ("colorbalancergb", {"contrast": 0.0, "vibrance": 0.0}),
]


def zero_probe_node(ops: list[dict], pool: dict):
    present = {(n["op"], int(n.get("instance", 0))) for n in ops}
    for name, params in ZERO_NODES:
        if name not in pool:
            continue
        if pool[name]["multi"] or (name, 0) not in present:
            return {"op": name, "instance": free_instance(ops, name), "params": params}
    return None


def is_valid_graph(res: dict, op_count: int) -> bool:
    return (res.get("valid") is True and res.get("operable") is True
            and res.get("lowers_to_pipeline") is True and res.get("grade_lossless") is True
            and res.get("errors") == [] and res.get("unrepresentable_constructs") == []
            and res.get("op_count") == op_count
            and isinstance(res.get("graph_hash"), str) and len(res.get("graph_hash", "")) == 64)


def fuzz_graphs(kernel: Kernel, tmp: Path):
    schema = json.loads(subprocess.run([CLI, "schema", "ops"], capture_output=True, text=True,
                                       timeout=60).stdout)
    mask_contract = json.loads(subprocess.run([CLI, "schema", "masks"], capture_output=True,
                                              text=True, timeout=60).stdout)
    required_extra = frozenset((mask_contract.get("ai") or {}).get("requirements") or {})
    rng = random.Random(SEED)
    synth = ParamSynth(rng, required_extra)
    pool = discover_pool(kernel, schema, synth)
    check("op_pool_from_engine_schema", len(pool) >= MIN_OP_POOL,
          f"{len(pool)} of {len(schema)} catalog ops accepted")
    check("op_pool_covers_masks_and_multi_instance",
          sum(1 for f in pool.values() if f["mask"]) >= 20
          and sum(1 for f in pool.values() if f["multi"]) >= 8)

    hashes: list[str] = []
    graph_hashes: dict[int, str] = {}
    graph_ops: dict[int, list[dict]] = {}
    hash_owner: dict[str, str] = {}
    collisions: list[str] = []
    stats = {"mask": 0, "disabled": 0, "multi": 0, "multi_op": 0}
    bad: list[str] = []

    for i in range(GRAPH_COUNT):
        ops = make_graph(rng, schema, pool, synth)["ops"]
        if any("mask" in n for n in ops):
            stats["mask"] += 1
        if any(n.get("enabled", True) is False for n in ops):
            stats["disabled"] += 1
        if len(ops) > 1:
            stats["multi_op"] += 1
        if any(int(n.get("instance", 0)) > 0 for n in ops):
            stats["multi"] += 1

        # WHY: step 1 — canonical hash determinism plus the valid/operable/lossless contract.
        r1 = kernel.call("grade.validate", {"doc": "fuzz", "ops": ops})
        if "error" in r1:
            bad.append(f"graph#{i} error: {r1['error']['message'][:110]}")
            continue
        res = r1["result"]
        if not is_valid_graph(res, len(ops)):
            bad.append(f"graph#{i} invalid: valid={res.get('valid')} op={res.get('operable')} "
                       f"lossless={res.get('grade_lossless')} errs={res.get('errors')} "
                       f"unrep={res.get('unrepresentable_constructs')} ops={json.dumps(ops)[:160]}")
            continue
        h = res["graph_hash"]

        # WHY: step 2 — JSON key-order invariance: reversed object keys hash identically.
        r2 = kernel.call("grade.validate", {"doc": "fuzz", "ops": reverse_keys(ops)})
        if "error" in r2 or r2["result"].get("graph_hash") != h:
            bad.append(f"graph#{i} key-order sensitivity: {json.dumps(ops)[:160]}")
            continue

        # WHY: step 3 — one metamorphic branch per graph, cycled deterministically.
        mode = i % 4
        if mode == 0:
            # WHY: negative-zero folding — 0.0 and -0.0 must hash identically.
            node = zero_probe_node(ops, pool)
            if node is None:
                bad.append(f"graph#{i} no zero probe candidate")
                continue
            ra = kernel.call("grade.validate", {"doc": "fuzz", "ops": ops + [node]})
            rb = kernel.call("grade.validate", {"doc": "fuzz", "ops": ops + [negate_zeros(node)]})
            if "error" in ra or "error" in rb:
                bad.append(f"graph#{i} zero probe rejected: {json.dumps(node)[:120]}")
                continue
            if ra["result"]["graph_hash"] != rb["result"]["graph_hash"]:
                bad.append(f"graph#{i} negative-zero changed the hash")
                continue
            if not (is_valid_graph(ra["result"], len(ops) + 1)
                    and is_valid_graph(rb["result"], len(ops) + 1)):
                bad.append(f"graph#{i} zero probe not valid/operable/lossless")
                continue
        elif mode == 1:
            # WHY: disabled-op invariance — a disabled node stays valid, operable and
            # WHY: lossless, is recorded as one more node, and changes the record hash.
            src = ops[0]
            variant = ops + [{"op": src["op"], "instance": free_instance(ops, src["op"]),
                              "params": src["params"], "enabled": False}]
            rv = kernel.call("grade.validate", {"doc": "fuzz", "ops": variant})
            if "error" in rv:
                bad.append(f"graph#{i} disabled-op rejected: {rv['error']['message'][:110]}")
                continue
            vr = rv["result"]
            if not is_valid_graph(vr, len(ops) + 1):
                bad.append(f"graph#{i} disabled-op graph invalid: {vr.get('errors')} "
                           f"{vr.get('unrepresentable_constructs')}")
                continue
            if vr["graph_hash"] == h:
                bad.append(f"graph#{i} disabled-op vanished from the canonical record")
                continue
        elif mode == 2:
            # WHY: identity-op invariance — an identity exposure layer keeps the graph
            # WHY: valid/operable/lossless and is recorded (never silently dropped).
            variant = ops + [{"op": "exposure", "instance": free_instance(ops, "exposure"),
                              "params": {"exposure": 0.0, "black": 0.0}}]
            rv = kernel.call("grade.validate", {"doc": "fuzz", "ops": variant})
            if "error" in rv:
                bad.append(f"graph#{i} identity-op rejected: {rv['error']['message'][:110]}")
                continue
            vr = rv["result"]
            if not is_valid_graph(vr, len(ops) + 1):
                bad.append(f"graph#{i} identity-op graph invalid: {vr.get('errors')} "
                           f"{vr.get('unrepresentable_constructs')}")
                continue
            if vr["graph_hash"] == h:
                bad.append(f"graph#{i} identity-op vanished from the canonical record")
                continue
        else:
            # WHY: layer-order sensitivity — reversing a multi-op graph changes the
            # WHY: hash, and a single-op graph must re-validate to the very same hash.
            if len(ops) >= 2:
                rv = kernel.call("grade.validate", {"doc": "fuzz", "ops": list(reversed(ops))})
                if "error" in rv:
                    bad.append(f"graph#{i} reversed-order rejected: {rv['error']['message'][:110]}")
                    continue
                vr = rv["result"]
                if not is_valid_graph(vr, len(ops)):
                    bad.append(f"graph#{i} reversed-order graph invalid: {vr.get('errors')}")
                    continue
                if vr["graph_hash"] == h:
                    bad.append(f"graph#{i} layer order is not part of the canonical hash")
                    continue
            else:
                rr = kernel.call("grade.validate", {"doc": "fuzz", "ops": ops})
                if "error" in rr or rr["result"].get("graph_hash") != h:
                    bad.append(f"graph#{i} not deterministic")
                    continue
        canon = json.dumps(ops, sort_keys=True, separators=(",", ":"))
        if h in hash_owner and hash_owner[h] != canon:
            collisions.append(f"graph#{i}: {h[:12]} shared by two distinct graphs")
            continue
        hash_owner[h] = canon
        hashes.append(h)
        graph_hashes[i] = h
        graph_ops[i] = ops

    check(f"fuzz_{GRAPH_COUNT}_graphs_valid_operable_lossless", not bad, "; ".join(bad[:3]))
    check("fuzz_distinct_graphs_never_collide_on_graph_hash", not collisions,
          "; ".join(collisions[:3]))
    # WHY: identical op lists legitimately collapse to one hash, so the distinct
    # WHY: count is bounded by the generated graph space rather than by GRAPH_COUNT.
    check("fuzz_graphs_cover_a_wide_hash_space", len(set(hashes)) >= 700,
          f"{len(set(hashes))} distinct hashes of {len(hashes)}")
    check("fuzz_pool_exercises_masks_disabled_multi_instance_order",
          stats["mask"] > 50 and stats["disabled"] > 50 and stats["multi"] > 50
          and stats["multi_op"] > 200, json.dumps(stats))
    return [(graph_ops[i], graph_hashes[i]) for i in sorted(graph_hashes)]


def round_trip(kernel: Kernel, tmp: Path, samples: list[tuple[list[dict], str]]) -> None:
    if not samples:
        check("roundtrip_sample_available", False, "fuzzer produced no graphs")
        return
    step = max(1, len(samples) // ROUND_TRIP_SAMPLES)
    chosen = samples[::step][:ROUND_TRIP_SAMPLES]
    failures: list[str] = []
    cases = 0
    for k, (ops, want_hash) in enumerate(chosen):
        branch = f"rt{k}"
        imp_branch = f"imp{k}"
        try:
            kernel.result("branch.create", {"doc": "fuzz", "name": branch})
        except RuntimeError as exc:
            failures.append(f"rt{k} branch.create: {exc}")
            continue
        applied = kernel.result("grade.apply", {"doc": "fuzz", "branch": branch, "expect_head": "*",
                                                "ops": ops,
                                                "actor": {"kind": "human", "id": "p20-fuzzer"}})
        if applied.get("graph_hash") != want_hash:
            failures.append(f"rt{k} grade.apply hash differs from grade.validate")
            continue
        btg = tmp / f"{branch}.btgrade"
        exported = kernel.result("grade.export", {"doc": "fuzz", "branch": branch, "path": str(btg)})
        if exported.get("graph_hash") != want_hash or exported.get("lossless") is not True:
            failures.append(f"rt{k} export hash/lossless: {exported.get('lossless')}")
            continue
        doc = json.loads(btg.read_text())
        if doc.get("format") != "blazingtable-grade" or doc.get("graph_hash") != want_hash:
            failures.append(f"rt{k} .btgrade envelope mismatch: {doc.get('format')}")
            continue
        emitted = [(n.get("op"), int(n.get("instance", 0)), n.get("enabled", True))
                   for n in doc.get("ops", [])]
        expected = [(n["op"], int(n.get("instance", 0)), n.get("enabled", True)) for n in ops]
        if emitted != expected:
            failures.append(f"rt{k} .btgrade ops drifted: {emitted} vs {expected}")
            continue
        imported = kernel.result("grade.import", {"doc": "fuzz", "path": str(btg), "branch": imp_branch})
        if imported.get("graph_hash") != want_hash:
            failures.append(f"rt{k} import hash differs: {imported.get('graph_hash', '')[:12]}")
            continue
        validated = kernel.result("grade.validate", {"doc": "fuzz", "branch": imp_branch})
        if validated.get("graph_hash") != want_hash or validated.get("valid") is not True:
            failures.append(f"rt{k} committed graph does not re-validate to its hash")
            continue
        cases += 1
    check("btgrade_roundtrip_apply_export_import_graph_hash",
          not failures and cases == len(chosen),
          f"{cases}/{len(chosen)} graphs identical" if not failures else "; ".join(failures[:3]))


BAD_BUDGETS = ["nan", "NaN", "inf", "-inf", "Infinity", -1, "0", "10abc", "", "1e400",
               "0x10", "3.5abc", "2 3", " 5", "+", "--", 1e300]
BAD_BATCH_FLAGS = [
    ["--parallel", "nan"], ["--parallel", "0"], ["--parallel", "-2"], ["--parallel", "2x"],
    ["--width", "10abc"], ["--width", "-3"], ["--width", "1e9"],
    ["--height", "10abc"], ["--vp", "10x"], ["--vp", "10x20abc"], ["--vp", "axb"],
    ["--vp", "x20"], ["--quality", "150"], ["--quality", "90.5"], ["--quality", "abc"],
    ["--bpp", "12"], ["--bpp", "16abc"], ["--budget-mb", "-1"], ["--budget-mb", "4x"],
    ["--ai-cache-mb", "10x"], ["--ai-idle-sec", "-5"],
]
BAD_MATCH_FLAGS = [
    ["--skin-weight", "nan"], ["--skin-weight", "inf"], ["--skin-weight", "-inf"],
    ["--skin-weight", "abc"], ["--skin-weight", ""],
    ["--max-dim", "-5"], ["--max-dim", "10abc"], ["--max-dim", "1.5"],
    ["--iters", "1.5"], ["--iters", "abc"],
]


def numeric_boundaries(tmp: Path, fixture: Path) -> None:
    env = dict(os.environ, BLAZINGTABLE_BTCACHE_DIR=str(tmp / "iso_cache"))
    leaked: list[str] = []
    for token in BAD_BUDGETS:
        rc, out, err = run_cli(["cache", "evict", "--budget-mb", str(token), "--json"], env=env)
        if rc != 2 or "--budget-mb" not in err or "ok\":true" in out:
            leaked.append(f"cache evict --budget-mb {token!r}: rc={rc} out={out[:60]!r} "
                          f"err={err[:70]!r}")
    rc, out, err = run_cli(["cache", "evict", "--budget-mb"], env=env)
    if rc != 2 or "--budget-mb" not in err:
        leaked.append(f"cache evict --budget-mb (missing value): rc={rc} err={err[:70]!r}")
    check("cache_evict_rejects_nonfinite_negative_garbage_budget", not leaked,
          "; ".join(leaked[:3]))

    rc, out, err = run_cli(["cache", "evict", "--budget-mb", "2", "--json"], env=env)
    doc = json.loads(out) if out.strip().startswith("{") else {}
    check("cache_evict_accepts_explicit_positive_budget",
          rc == 0 and doc.get("ok") is True and "feature_cache" in doc, f"rc={rc} {err[:90]}")

    bad_batch: list[str] = []
    for flags in BAD_BATCH_FLAGS:
        rc, out, err = run_cli(["batch", str(tmp / "out"), *flags], env=env)
        if rc != 2 or "blazingtable batch:" not in err:
            bad_batch.append(f"batch {' '.join(flags)}: rc={rc} err={err[:80]!r}")
    check("batch_rejects_malformed_numeric_flags", not bad_batch, "; ".join(bad_batch[:3]))

    rc, out, err = run_cli(["cache", "precompute", str(fixture), "--width", "10abc"], env=env)
    check("cache_precompute_rejects_malformed_width", rc == 2 and "--width" in err,
          f"rc={rc} {err[:90]}")

    bad_match: list[str] = []
    for flags in BAD_MATCH_FLAGS:
        rc, out, err = run_cli(["match", "--source", str(fixture), "--reference", str(fixture),
                                *flags, "--json"], env=env)
        parsed = json.loads(out) if out.strip().startswith("{") else None
        if rc != 2 or parsed is None or parsed.get("ok") is not False \
                or parsed.get("code") != "USAGE":
            bad_match.append(f"match {' '.join(flags)}: rc={rc} out={out[:80]!r}")
    check("match_rejects_malformed_numeric_flags", not bad_match, "; ".join(bad_match[:3]))

    # WHY: .btcache budget env tokens: malformed and negative values are rejected
    # WHY: loudly and keep the configured default (never wrapped, never silent).
    env_base = dict(env)
    env_base.pop("BLAZINGTABLE_BTCACHE_BUDGET_MB", None)
    env_base.pop("BLAZINGTABLE_BTCACHE_BUDGET_BYTES", None)
    env_bad: list[str] = []
    for name, raw in (("BLAZINGTABLE_BTCACHE_BUDGET_MB", "nan"),
                      ("BLAZINGTABLE_BTCACHE_BUDGET_MB", "-5"),
                      ("BLAZINGTABLE_BTCACHE_BUDGET_MB", "2gb"),
                      ("BLAZINGTABLE_BTCACHE_BUDGET_BYTES", "12x")):
        e = dict(env_base)
        e[name] = raw
        rc, out, err = run_cli(["cache", "status", "--json"], env=e)
        doc = json.loads(out) if out.strip().startswith("{") else {}
        fc = doc.get("feature_cache") or {}
        if not (rc == 0 and doc.get("ok") is True and fc.get("budget_bytes") == DEFAULT_CACHE_BYTES
                and "[FEATURE_CACHE_INVALID_BUDGET]" in err and name in err):
            env_bad.append(f"{name}={raw}: rc={rc} budget={fc.get('budget_bytes')} "
                           f"err={err[:90]!r}")
    check("feature_cache_env_rejects_invalid_budget_loudly", not env_bad, "; ".join(env_bad[:3]))

    e = dict(env_base)
    e["BLAZINGTABLE_BTCACHE_BUDGET_MB"] = "2"
    rc, out, err = run_cli(["cache", "status", "--json"], env=e)
    fc = (json.loads(out) if out.strip().startswith("{") else {}).get("feature_cache") or {}
    check("feature_cache_env_accepts_valid_mib_budget",
          rc == 0 and fc.get("budget_bytes") == 2 * 1024 * 1024
          and "[FEATURE_CACHE_INVALID_BUDGET]" not in err,
          f"budget={fc.get('budget_bytes')} err={err[:80]}")

    rc, out, err = run_cli(["cache", "status", "--json"], env=env_base)
    fc = (json.loads(out) if out.strip().startswith("{") else {}).get("feature_cache") or {}
    check("feature_cache_env_default_budget_when_omitted",
          rc == 0 and fc.get("budget_bytes") == DEFAULT_CACHE_BYTES
          and "[FEATURE_CACHE_INVALID_BUDGET]" not in err,
          f"budget={fc.get('budget_bytes')} err={err[:80]}")


def match_contract(kernel: Kernel, fixture: Path) -> None:
    rc, out, err = run_cli(["match", "--source", str(fixture), "--reference", str(fixture),
                            "--json"], timeout=300)
    doc = json.loads(out) if out.strip().startswith("{") else {}
    ops = doc.get("ops")
    check("match_ok_true_never_carries_empty_ops",
          rc == 0 and doc.get("ok") is True and isinstance(ops, list) and len(ops) >= 1,
          f"rc={rc} ok={doc.get('ok')} ops={json.dumps(ops)[:120]} {err[-120:]}")
    if isinstance(ops, list) and ops:
        rv = kernel.call("grade.validate", {"doc": "fuzz", "ops": ops})
        ok = "error" not in rv and is_valid_graph(rv["result"], len(ops))
        check("match_ops_validate_against_grade_contract", ok,
              "error" if "error" in rv else json.dumps(rv["result"])[:160])


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="p20-fuzz-") as td:
        tmp = Path(td)
        fixture = tmp / "fixture.png"
        btio.write_png8_rgb(fixture, 8, 8, bytes([200, 120, 60] * 64))
        kernel = Kernel(tmp / "session-store", tmp / "session.err")
        try:
            kernel.result("doc.open", {"doc": "fuzz", "path": str(fixture)})
            base = kernel.result("grade.apply", {"doc": "fuzz", "expect_head": "*", "ops": [],
                                                 "actor": {"kind": "human", "id": "p20-fuzzer"}})
            check("kernel_doc_open_and_base_commit", len(base.get("commit", "")) == 64,
                  base.get("commit", "")[:16])
            samples = fuzz_graphs(kernel, tmp)
            round_trip(kernel, tmp, samples)
            match_contract(kernel, fixture)
        finally:
            kernel.close()
        numeric_boundaries(tmp, fixture)
    print(f"P20 fuzz: {PASS} passed, {FAIL} failed, {GRAPH_COUNT} graphs in {elapsed():.1f}s")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
