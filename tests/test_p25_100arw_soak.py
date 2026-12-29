#!/usr/bin/env python3
"""P25-3 -- 100-frame Sony a7 II .ARW decisional soak & stability suite (issue 43).

Live path (only when everything local is present):
  * the bench/corpus/sony-a7ii-random-100 corpus (100 RAW frames: .ARW
    plus any .dng companions in that folder) resolved at runtime from
    this worktree or a sibling checkout -- never a baked absolute path;
  * installed hs-decide-1-flash weights proven by
    "blazingtable models verify --model hs-decide-1-flash --json";
  * one warm Studio Kernel agent session (agent --serve) driven over
    JSON-RPC: decisional.warm, then shoot.cull {decisional: true}
    across all 100 frames, serialized under nice -n 10 and
    with-lock.sh blazingtable-render when that helper is on PATH.

Assertions cover the full report contract (envelope, exact 100 distinct
items, finite scores, keeper/cull/star ranges, hybrid decisional mode,
burst winners, pipeline telemetry), warm-inference accounting
(warm_infer_count delta == 100), zero orphaned decide_worker.py
helpers after clean shutdown, bounded sampled peak RSS, and an
unchanged read-only source corpus (no new sidecars or writes).

When the corpus, weights, interpreter or built binary are absent (for
example cloud CI) the live soak prints [SKIP] with the reason and the
suite still exits 0 after running internal self-tests over the report
validator, the verify parser, corpus snapshots and the ps RSS parser.
Self-test fixtures are synthetic JSON only -- no live MLX numbers are
ever fabricated.
"""
from __future__ import annotations

import copy
import json
import math
import os
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

CLI = btio.CLI
MODEL_ID = "hs-decide-1-flash"
CORPUS_NAME = "sony-a7ii-random-100"
RAW_SUFFIXES = {".arw", ".dng"}
SIDECAR_SUFFIXES = {".xmp", ".btgrade"}
EXPECTED_FRAMES = 100
MAX_PEAK_RSS_MB = 12288.0
LOCK_NAME = "blazingtable-render"

PASS, FAIL = 0, 0
SKIPS: list = []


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
    SKIPS.append(name)
    print(f"[SKIP] {name}: {reason}", flush=True)


def corpus_candidates() -> list:
    """Runtime-resolved corpus locations: env override, then this tree, then ancestors."""
    out = []
    env_dir = os.environ.get("BLAZINGTABLE_100ARW_CORPUS")
    if env_dir:
        out.append(Path(env_dir))
    out.append(ROOT / "bench" / "corpus" / CORPUS_NAME)
    for anc in list(ROOT.parents)[:4]:
        out.append(anc / "bench" / "corpus" / CORPUS_NAME)
        out.append(anc / "blazingtable" / "bench" / "corpus" / CORPUS_NAME)
    seen = []
    for cand in out:
        if cand not in seen:
            seen.append(cand)
    return seen


def find_corpus():
    for cand in corpus_candidates():
        if cand.is_dir():
            return cand
    return None


def corpus_frames(corpus: Path) -> list:
    return sorted(p for p in corpus.iterdir()
                  if p.is_file() and p.suffix.lower() in RAW_SUFFIXES)


def snapshot_corpus(corpus: Path) -> dict:
    """Map every file under the corpus to (size, mtime_ns) for read-only proof."""
    snap = {}
    for path in sorted(corpus.rglob("*")):
        if path.is_file():
            st = path.stat()
            snap[path.relative_to(corpus).as_posix()] = (st.st_size, st.st_mtime_ns)
    return snap


def sidecar_relpaths(snap: dict) -> set:
    return {rel for rel in snap if Path(rel).suffix.lower() in SIDECAR_SUFFIXES}


def parse_models_verify(text: str):
    """Parse the models verify JSON report; return (ready, info)."""
    info = {"models_dir": "", "mlx_python": "", "code": "", "error": ""}
    try:
        doc = json.loads(text)
    except (ValueError, TypeError):
        info["error"] = "verify output is not JSON"
        return False, info
    if not isinstance(doc, dict):
        info["error"] = "verify output is not an object"
        return False, info
    info["models_dir"] = str(doc.get("models_dir") or "")
    info["mlx_python"] = str(doc.get("mlx_python") or "")
    info["code"] = str(doc.get("code") or "")
    info["error"] = str(doc.get("error") or "")
    if doc.get("ok") is not True:
        return False, info
    models = doc.get("models") or []
    if isinstance(models, list) and models:
        entry = next((m for m in models if isinstance(m, dict) and m.get("id") == MODEL_ID), None)
        if entry is None or entry.get("installed") is not True or entry.get("verified") is not True:
            info["error"] = MODEL_ID + " entry missing or unverified"
            return False, info
    return True, info


def derive_model_dir(models_dir: str):
    """Return the hs-decide-1-flash bundle dir under a verified models root, if present."""
    if not models_dir:
        return None
    root = Path(models_dir)
    nested = root / MODEL_ID
    if (nested / "model.safetensors").is_file():
        return nested
    if (root / "model.safetensors").is_file():
        return root
    return None


def wrap_serialized(cmd, lock_timeout_s: str = "7200") -> list:
    """Prefix nice -n 10 and, when available, with-lock.sh serialization."""
    argv = [str(a) for a in cmd]
    nice = shutil.which("nice")
    if nice:
        argv = [nice, "-n", "10", *argv]
    lock = shutil.which("with-lock.sh")
    if lock:
        argv = [lock, LOCK_NAME, lock_timeout_s, "--", *argv]
    return argv


def run_cmd(cmd, timeout: int = 300, env: dict | None = None):
    try:
        return subprocess.run([str(a) for a in cmd], capture_output=True, text=True,
                              timeout=timeout, cwd=str(ROOT),
                              env=env if env is not None else os.environ.copy())
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(cmd, 124, "", f"timeout: {exc}")


def parse_ps_rows(text: str) -> list:
    """Parse ps pid/ppid/rss/command rows."""
    rows = []
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 3:
            continue
        try:
            pid, ppid, rss_kb = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            continue
        rows.append((pid, ppid, rss_kb, parts[3].strip() if len(parts) > 3 else ""))
    return rows


def tree_pids_and_rss(rows: list, root_pid: int):
    """Return (descendant pid set including root, summed RSS MB) for a process tree."""
    children: dict = {}
    rss_by_pid = {}
    for pid, ppid, rss_kb, _cmd in rows:
        children.setdefault(ppid, []).append(pid)
        rss_by_pid[pid] = rss_kb
    seen = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, []))
    total_kb = sum(rss_by_pid.get(pid, 0.0) for pid in seen)
    return seen, total_kb / 1024.0


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    r = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    stat = r.stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def _finite_walk(value, path: str, problems: list) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            problems.append(path + " non-finite float " + repr(value))
    elif isinstance(value, dict):
        for key, sub in value.items():
            _finite_walk(sub, path + "." + str(key), problems)
    elif isinstance(value, list):
        for idx, sub in enumerate(value):
            _finite_walk(sub, f"{path}[{idx}]", problems)


def _num(item: dict, key: str):
    val = item.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def compute_burst_stats(doc: dict):
    items = doc.get("items") or []
    bursts = Counter(str(it.get("burst_id") or "") for it in items if isinstance(it, dict))
    winners = sum(1 for it in items if isinstance(it, dict) and it.get("is_burst_winner") is True)
    flags = Counter(str(it.get("flag") or "") for it in items if isinstance(it, dict))
    return len(bursts), winners, flags


def validate_soak_report(doc, expected_names: set) -> dict:
    """Validate a decisional cull report; return {category: [problems]}."""
    cats = {"envelope": [], "items": [], "finite": [], "ranges": [], "modes": [],
            "bursts": [], "pipeline": []}
    if not isinstance(doc, dict):
        cats["envelope"].append("report is not a JSON object")
        return cats
    if doc.get("ok") is not True:
        cats["envelope"].append("ok is not true")
    if doc.get("read_only") is not True:
        cats["envelope"].append("read_only is not true (RPC soak must be read-only)")
    if doc.get("decision_mode") != "hybrid_decisional":
        cats["envelope"].append("decision_mode=" + repr(doc.get("decision_mode")))
    if doc.get("count") != len(expected_names):
        cats["envelope"].append("count=" + repr(doc.get("count")) + " want " + str(len(expected_names)))
    items = doc.get("items")
    if not isinstance(items, list):
        cats["items"].append("items is not a list")
        return cats
    if len(items) != len(expected_names):
        cats["items"].append("len(items)=" + str(len(items)) + " want " + str(len(expected_names)))
    _finite_walk(items, "items", cats["finite"])
    names = []
    winners_by_burst: Counter = Counter()
    required = ("path", "ok", "keeper_score_1to10", "cull_score", "composite_score",
                "flag", "star_rating", "decision_mode", "burst_id")
    for idx, item in enumerate(items):
        tag = f"items[{idx}]"
        if not isinstance(item, dict):
            cats["items"].append(tag + " is not an object")
            continue
        missing = [k for k in required if k not in item]
        if missing:
            cats["items"].append(tag + " missing keys " + str(missing))
            continue
        names.append(Path(str(item.get("path"))).name)
        if item.get("ok") is not True:
            cats["items"].append(tag + " ok is not true")
        if item.get("decision_mode") != "hybrid_decisional":
            cats["modes"].append(tag + " decision_mode=" + repr(item.get("decision_mode")))
        keeper = _num(item, "keeper_score_1to10")
        if keeper is None or not (1.0 <= keeper <= 10.0):
            cats["ranges"].append(tag + " keeper_score_1to10=" + repr(item.get("keeper_score_1to10")))
        cull = _num(item, "cull_score")
        if cull is None or not (0.0 <= cull <= 100.0):
            cats["ranges"].append(tag + " cull_score=" + repr(item.get("cull_score")))
        for key in ("blur_noul", "under_noul", "hiclip_noul", "denoise_noul"):
            if key in item:
                val = _num(item, key)
                if val is None or not (0.0 <= val <= 1.0):
                    cats["ranges"].append(tag + " " + key + "=" + repr(item.get(key)))
        if item.get("flag") not in ("pick", "reject", "review"):
            cats["ranges"].append(tag + " flag=" + repr(item.get("flag")))
        star = item.get("star_rating")
        if isinstance(star, bool) or not isinstance(star, (int, float)) or int(star) != star \
                or not (0 <= int(star) <= 5):
            cats["ranges"].append(tag + " star_rating=" + repr(star))
        burst = str(item.get("burst_id") or "")
        if not burst:
            cats["bursts"].append(tag + " empty burst_id")
        elif item.get("is_burst_winner") is True:
            winners_by_burst[burst] += 1
    if sorted(names) != sorted(expected_names):
        cats["items"].append(
            "distinct item names " + str(len(set(names)))
            + " missing=" + str(sorted(expected_names - set(names))[:3])
            + " extra=" + str(sorted(set(names) - expected_names)[:3]))
    for burst, count in winners_by_burst.items():
        if count > 1:
            cats["bursts"].append("burst " + burst + " has " + str(count) + " winners")
    if items and not winners_by_burst:
        cats["bursts"].append("no burst winner flagged")
    pipe = doc.get("pipeline")
    if not isinstance(pipe, dict):
        cats["pipeline"].append("pipeline block missing")
    else:
        if pipe.get("count") != len(expected_names):
            cats["pipeline"].append("pipeline.count=" + repr(pipe.get("count")))
        if pipe.get("mode") not in ("serial", "pipelined"):
            cats["pipeline"].append("pipeline.mode=" + repr(pipe.get("mode")))
        for key in ("model_start_ms", "infer_total_ms", "wall_ms", "photos_per_sec"):
            val = _num(pipe, key)
            if val is None or not math.isfinite(val):
                cats["pipeline"].append("pipeline." + key + "=" + repr(pipe.get(key)))
        wall = _num(pipe, "wall_ms") or 0.0
        pps = _num(pipe, "photos_per_sec") or 0.0
        infer = _num(pipe, "infer_total_ms") or 0.0
        if wall <= 0 or pps <= 0 or infer <= 0:
            cats["pipeline"].append(
                f"pipeline wall/infer/pps must be positive (wall={wall} infer={infer} pps={pps})")
        elif abs(pps - len(expected_names) * 1000.0 / wall) > 0.01 + 0.01 * pps:
            cats["pipeline"].append(f"pipeline.photos_per_sec={pps} inconsistent with wall_ms={wall}")
    return cats


def result_of(resp: dict) -> dict:
    return resp.get("result") if isinstance(resp.get("result"), dict) else {}


def error_of(resp: dict) -> dict:
    return resp.get("error") if isinstance(resp.get("error"), dict) else {}


class AgentSession:
    def __init__(self, store_dir: Path, env: dict, argv: list | None = None):
        cmd = [str(a) for a in argv] if argv is not None else wrap_serialized(
            [CLI, "agent", "--serve", "--store", store_dir])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))
        self.next_id = 0
        self._buf = bytearray()

    def _read_line(self, fd: int, deadline: float):
        """Frame one \n-terminated line on the stdout byte buffer; None at EOF."""
        while True:
            end = self._buf.find(b"\n")
            if end >= 0:
                line = bytes(self._buf[:end])
                del self._buf[:end + 1]
                return line
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self._buf.clear()
                raise TimeoutError("deadline elapsed with a partial line buffered")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                self._buf.clear()
                raise TimeoutError("deadline elapsed waiting for stdout readability")
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._buf:
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line
                return None
            self._buf.extend(chunk)

    def call(self, method: str, params: dict | None = None, timeout: float = 120.0) -> dict:
        self.next_id += 1
        req = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        fd = self.proc.stdout.fileno()
        # WHY: monotonic deadline plus select framing keeps a child that stops emitting
        # WHY: newlines from hanging the soak forever on a blocking readline().
        deadline = time.monotonic() + timeout
        line = ""
        try:
            while True:
                raw = self._read_line(fd, deadline)
                if raw is None:
                    break
                line = raw.decode("utf-8", "replace")
                if line.strip():
                    break
        except TimeoutError as exc:
            self._buf.clear()
            raise TimeoutError(f"{method}: {exc} (timeout={timeout:g}s)") from None
        if not line.strip():
            return {"_error": "no response", "stderr": ""}
        # WHY: strict constants keep a literal NaN/Infinity token from parsing into a
        # WHY: float that would then need a second pass to catch; it fails here instead.
        try:
            return json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        except json.JSONDecodeError:
            return {"_error": "invalid JSON response: " + line[:200]}
        except ValueError:
            return {"_error": "non-finite JSON constant in response: " + line[:200]}

    def close(self, timeout: float = 30.0) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)


def sample_tree(root_pid: int):
    proc = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,command="],
                          capture_output=True, text=True)
    rows = parse_ps_rows(proc.stdout or "")
    pids, rss_mb = tree_pids_and_rss(rows, root_pid)
    helpers = {pid for pid, _ppid, _rss, cmd in rows
               if pid in pids and "decide_worker.py" in cmd}
    return rss_mb, helpers


def synthetic_item(name: str, idx: int) -> dict:
    return {
        "path": "/synthetic/" + name, "ok": True, "burst_id": f"burst_{idx // 3}",
        "cull_score": 50.0 + (idx % 51), "raw_sharpness": 3.0, "focus_sharpness": 40.0,
        "composite_score": 55.0, "is_burst_winner": idx % 3 == 0,
        "decision_mode": "hybrid_decisional",
        "flag": ("pick", "review", "reject")[idx % 3],
        "star_rating": idx % 6, "color_label": "", "unresolved_review": False,
        "keeper_score_1to10": 5.5, "blur_noul": 0.1, "under_noul": 0.2,
        "hiclip_noul": 0.0, "denoise_noul": 0.3,
        "cpu_ms": 1.0, "wall_ms": 2.0, "ms": 2.0,
    }


def synthetic_doc(names: list) -> dict:
    items = [synthetic_item(n, i) for i, n in enumerate(names)]
    return {
        "ok": True, "read_only": True, "decision_mode": "hybrid_decisional",
        "count": len(names), "policy": "p21-decisional-cull",
        "pipeline": {"mode": "serial", "count": len(names), "telemetry_ms": 100.0,
                     "model_start_ms": 0.0, "infer_total_ms": 900.0, "wall_ms": 1000.0,
                     "photos_per_sec": len(names) * 1000.0 / 1000.0},
        "items": items,
    }


def test_selftest_validator() -> None:
    names = [f"frame{i:03d}.ARW" for i in range(100)]
    good = synthetic_doc(names)
    probs = validate_soak_report(good, set(names))
    check("selftest_validator_accepts_good_doc",
          all(not v for v in probs.values()), str({k: v[:1] for k, v in probs.items() if v}))

    def corrupt(mutate):
        doc = copy.deepcopy(good)
        mutate(doc)
        return validate_soak_report(doc, set(names))

    cases = [
        ("nan_keeper", "finite", lambda d: d["items"][0].__setitem__("keeper_score_1to10", float("nan"))),
        ("inf_composite", "finite", lambda d: d["items"][1].__setitem__("composite_score", float("inf"))),
        ("keeper_out_of_range", "ranges", lambda d: d["items"][2].__setitem__("keeper_score_1to10", 11.0)),
        ("cull_out_of_range", "ranges", lambda d: d["items"][3].__setitem__("cull_score", -1.0)),
        ("star_out_of_range", "ranges", lambda d: d["items"][4].__setitem__("star_rating", 6)),
        ("bad_flag", "ranges", lambda d: d["items"][5].__setitem__("flag", "maybe")),
        ("telemetry_mode", "modes", lambda d: d["items"][6].__setitem__("decision_mode", "telemetry_only")),
        ("duplicate_path", "items", lambda d: d["items"][7].__setitem__("path", d["items"][0]["path"])),
        ("missing_item", "items", lambda d: d["items"].pop()),
        ("double_burst_winner", "bursts", lambda d: d["items"][1].__setitem__("is_burst_winner", True)),
        ("no_burst_winner", "bursts", lambda d: [it.__setitem__("is_burst_winner", False) for it in d["items"]]),
        ("bad_pipeline_pps", "pipeline", lambda d: d["pipeline"].__setitem__("photos_per_sec", 1.0)),
        ("envelope_not_ok", "envelope", lambda d: d.__setitem__("ok", False)),
        ("envelope_writable", "envelope", lambda d: d.__setitem__("read_only", False)),
    ]
    for label, category, mutate in cases:
        probs = corrupt(mutate)
        check(f"selftest_validator_rejects_{label}", bool(probs[category]),
              f"category={category} probs={probs[category][:1]}")
    burst_count, winners, flags = compute_burst_stats(good)
    check("selftest_burst_stats", burst_count == 34 and winners == 34
          and sum(flags.values()) == 100 and flags.get("pick", 0) > 0, str(flags))


def test_selftest_verify_parser() -> None:
    ok_doc = {"ok": True, "models_dir": "/models", "mlx_python": "/venv/bin/python",
              "models": [{"id": MODEL_ID, "installed": True, "verified": True}]}
    ready, info = parse_models_verify(json.dumps(ok_doc))
    check("selftest_verify_parser_accepts_ok", ready and info["mlx_python"].endswith("python"),
          str(info))
    check("selftest_verify_parser_model_id", MODEL_ID == "hs-decide-1-flash")
    bad_cases = [
        ("fail_loud", {"ok": False, "code": "MODEL_NOT_INSTALLED", "error": "missing"}),
        ("wrong_model", {"ok": True, "models": [{"id": "other-model", "installed": True, "verified": True}]}),
        ("unverified", {"ok": True, "models": [{"id": MODEL_ID, "installed": True, "verified": False}]}),
    ]
    for label, doc in bad_cases:
        ready_bad, _info = parse_models_verify(json.dumps(doc))
        check(f"selftest_verify_parser_rejects_{label}", not ready_bad)
    ready_bad, _info = parse_models_verify("not json at all")
    check("selftest_verify_parser_rejects_garbage", not ready_bad)
    with tempfile.TemporaryDirectory(prefix="bt_p25_modeldir_") as td:
        base = Path(td)
        check("selftest_derive_model_dir_absent", derive_model_dir(str(base)) is None)
        nested = base / MODEL_ID
        nested.mkdir(parents=True)
        (nested / "model.safetensors").write_bytes(b"x")
        check("selftest_derive_model_dir_nested", derive_model_dir(str(base)) == nested)
        check("selftest_derive_model_dir_empty", derive_model_dir("") is None)


def test_selftest_corpus_and_ps() -> None:
    # WHY: candidates must derive from this tree or an env override, never a baked
    # WHY: workstation path, so confinement is proved against ROOT ancestry instead.
    os.environ.pop("BLAZINGTABLE_100ARW_CORPUS", None)
    cands = corpus_candidates()
    ancestors = [ROOT] + list(ROOT.parents)[:4]
    confined = all(any(cand == anc or anc in cand.parents for anc in ancestors) for cand in cands)
    check("selftest_corpus_candidates_confined", confined and len(cands) >= 1,
          f"candidates={len(cands)}")
    needles = ["/" + "Users" + "/", "/" + "Volumes" + "/"]
    source = Path(__file__).read_text(encoding="utf-8")
    check("selftest_no_hardcoded_workstation_paths",
          all(n not in source for n in needles), f"needles={needles}")
    banned = ["depth" + " anything", "openai" + "/clip", "lfm" + "3"]
    low = source.lower()
    check("selftest_no_banned_model_references", all(b not in low for b in banned))

    rows = parse_ps_rows(
        "  100     1 102400 /bin/sh agent\n"
        "  101   100 204800 /venv/bin/python tools/decide_worker.py --model-dir /m\n"
        "  102   100  51200 blazingtable agent --serve\n"
        "  200     1  10240 unrelated\n")
    pids, rss_mb = tree_pids_and_rss(rows, 100)
    check("selftest_ps_tree_rss", pids == {100, 101, 102} and abs(rss_mb - 350.0) < 0.01,
          f"pids={sorted(pids)} rss_mb={rss_mb}")
    check("selftest_ps_helper_discovery",
          {pid for pid, _p, _r, cmd in rows if "decide_worker.py" in cmd} == {101})

    with tempfile.TemporaryDirectory(prefix="bt_p25_snap_") as td:
        base = Path(td)
        (base / "a.ARW").write_bytes(b"rawdata")
        (base / "b.dng").write_bytes(b"rawdata2")
        before = snapshot_corpus(base)
        check("selftest_snapshot_stable", snapshot_corpus(base) == before
              and not sidecar_relpaths(before))
        (base / "a.xmp").write_text("<x:xmpmeta/>", encoding="utf-8")
        after = snapshot_corpus(base)
        check("selftest_snapshot_detects_sidecar",
              sidecar_relpaths(after) == {"a.xmp"} and after != before)
        (base / "a.ARW").write_bytes(b"tampered!")
        after2 = snapshot_corpus(base)
        check("selftest_snapshot_detects_write", after2.get("a.ARW") != before.get("a.ARW"))


def test_selftest_serialize_wrap_shape() -> None:
    wrapped = wrap_serialized([CLI, "agent", "--serve"])
    text = " ".join(wrapped)
    check("selftest_wrap_shape", str(CLI) in text and "agent" in text
          and ("nice" in text or shutil.which("nice") is None), text[:200])


def _python_child(script: str) -> list:
    return [sys.executable, "-u", "-c", script]


def _child_tree_is_clean(root_pid: int) -> bool:
    rows = parse_ps_rows(subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,command="],
                                        capture_output=True, text=True).stdout or "")
    pids, _rss_mb = tree_pids_and_rss(rows, root_pid)
    return not [p for p in sorted(pids) if pid_alive(p)]


def test_selftest_session_framing() -> None:
    env = os.environ.copy()
    stall_script = ("import sys, time\n"
                    "sys.stdout.write('{\"jsonrpc\":\"2.0\",\"id\":1')\n"
                    "sys.stdout.flush()\n"
                    "time.sleep(60)\n")
    with tempfile.TemporaryDirectory(prefix="bt_p25_stall_") as td:
        sess = AgentSession(Path(td) / "store", env, argv=_python_child(stall_script))
        child_pid = sess.proc.pid
        raised = False
        elapsed = 0.0
        stalled = False
        try:
            t0 = time.monotonic()
            try:
                sess.call("stalled.method", timeout=0.3)
            except TimeoutError:
                raised = True
            elapsed = time.monotonic() - t0
            stalled = sess.proc.poll() is None
            buf_after_timeout = len(sess._buf)
        finally:
            sess.close(timeout=1.0)
        check("selftest_session_partial_line_times_out",
              raised and 0.25 <= elapsed <= 1.5,
              f"raised={raised} elapsed={elapsed:.3f}s timeout=0.3s")
        check("selftest_session_timeout_child_was_stalled", stalled,
              f"stalled_at_timeout={stalled}")
        check("selftest_session_timeout_clears_partial_buf",
              buf_after_timeout == 0,
              f"len(buf)={buf_after_timeout}")
        check("selftest_session_timeout_reaps_child_no_orphan",
              sess.proc.poll() is not None and _child_tree_is_clean(child_pid),
              f"pid={child_pid} poll={sess.proc.poll()}")

    framing_script = ("import sys, time\n"
                      "def emit(parts):\n"
                      "    for p in parts:\n"
                      "        sys.stdout.write(p)\n"
                      "        sys.stdout.flush()\n"
                      "        time.sleep(0.05)\n"
                      "    sys.stdout.write('\\n')\n"
                      "    sys.stdout.flush()\n"
                      "emit(['{\"jsonrpc\":\"2.0\",\"id\":1,', '\"result\":{\"ok\":true,',"
                      " '\"note\":\"split across chunks\"}}'])\n"
                      "emit(['{\"jsonrpc\":\"2.0\",\"id\":2,',"
                      " '\"result\":{\"ok\":true,\"items\":3}}'])\n"
                      "sys.stdin.read()\n")
    with tempfile.TemporaryDirectory(prefix="bt_p25_framing_") as td:
        sess = AgentSession(Path(td) / "store", env, argv=_python_child(framing_script))
        try:
            r1 = sess.call("first.method", timeout=10.0)
            r2 = sess.call("second.method", timeout=10.0)
            residual = len(sess._buf)
        finally:
            sess.close(timeout=5.0)
            orphans_clean = _child_tree_is_clean(sess.proc.pid)
        check("selftest_session_chunked_line_reassembled",
              r1.get("id") == 1 and result_of(r1) == {"ok": True, "note": "split across chunks"},
              json.dumps(r1)[:200])
        check("selftest_session_second_line_framed",
              r2.get("id") == 2 and result_of(r2) == {"ok": True, "items": 3}
              and residual == 0,
              json.dumps(r2)[:200] + f" residual_bytes={residual}")
        check("selftest_session_framing_reaps_child_no_orphan",
              sess.proc.poll() is not None and orphans_clean, f"pid={sess.proc.pid}")

    eof_script = ("import sys\n"
                  "sys.stdin.readline()\n"
                  "sys.stdout.write('{\"jsonrpc\":\"2.0\",\"id\":1')\n"
                  "sys.stdout.flush()\n")
    with tempfile.TemporaryDirectory(prefix="bt_p25_eof_") as td:
        sess = AgentSession(Path(td) / "store", env, argv=_python_child(eof_script))
        t0 = time.monotonic()
        try:
            resp = sess.call("eof.method", timeout=30.0)
            elapsed = time.monotonic() - t0
        finally:
            sess.close(timeout=5.0)
        check("selftest_session_eof_returns_early",
              isinstance(resp, dict) and "_error" in resp and elapsed < 5.0,
              f"elapsed={elapsed:.3f}s resp={json.dumps(resp)[:160]}")
        check("selftest_session_eof_reaps_child_no_orphan",
              sess.proc.poll() is not None and _child_tree_is_clean(sess.proc.pid),
              f"pid={sess.proc.pid}")
        eof_error = str(resp.get("_error", "")) if isinstance(resp, dict) else ""
        check("selftest_session_truncated_eof_invalid_json",
              "invalid JSON" in eof_error and "non-finite JSON constant" not in eof_error,
              eof_error[:200])

    nan_script = ("import sys\n"
                  "def emit(text):\n"
                  "    sys.stdout.write(text + '\\n')\n"
                  "    sys.stdout.flush()\n"
                  "sys.stdin.readline()\n"
                  "emit('{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"score\":NaN}}')\n"
                  "sys.stdin.read()\n")
    with tempfile.TemporaryDirectory(prefix="bt_p25_nan_") as td:
        sess = AgentSession(Path(td) / "store", env, argv=_python_child(nan_script))
        try:
            nan_resp = sess.call("nan.method", timeout=10.0)
        finally:
            sess.close(timeout=5.0)
        nan_error = str(nan_resp.get("_error", "")) if isinstance(nan_resp, dict) else ""
        check("selftest_session_nan_reports_nonfinite_constant",
              "non-finite JSON constant" in nan_error,
              nan_error[:200])


def run_live_soak() -> None:
    """Drive the real 100-frame decisional soak when corpus and weights exist."""
    missing = []
    corpus = find_corpus()
    if corpus is None:
        missing.append("100-frame corpus absent (no bench/corpus/" + CORPUS_NAME + " in this tree or a sibling checkout)")
    cli_ok = CLI.is_file()
    if not cli_ok:
        missing.append("blazingtable binary not built (run make build)")
    verify_ready = False
    info: dict = {}
    if cli_ok:
        proc = run_cmd(wrap_serialized([CLI, "models", "verify", "--model", MODEL_ID, "--json"]),
                       timeout=300)
        verify_ready, info = parse_models_verify(proc.stdout or "")
        if not verify_ready:
            detail = info.get("code") or info.get("error") or f"rc={proc.returncode}"
            missing.append("hs-decide-1-flash not verified by models verify (" + str(detail) + ")")
        elif not info.get("mlx_python"):
            missing.append("models verify ok but reported no mlx_python interpreter")
            verify_ready = False
    if missing:
        skip("live_100arw_soak", "; ".join(missing) + "; no live numbers fabricated")
        return
    assert corpus is not None
    frames = corpus_frames(corpus)
    arw_count = sum(1 for p in frames if p.suffix.lower() == ".arw")
    if not check("corpus_frame_count_100", len(frames) == EXPECTED_FRAMES,
                 f"{len(frames)} RAW frames ({arw_count} .ARW, {len(frames) - arw_count} .dng)"):
        skip("live_100arw_soak", "corpus present but frame count is not 100")
        return
    expected_names = {p.name for p in frames}
    check("corpus_frame_names_distinct", len(expected_names) == EXPECTED_FRAMES,
          f"distinct={len(expected_names)}")
    before = snapshot_corpus(corpus)

    env = os.environ.copy()
    # WHY: pinning the verified bundle and interpreter keeps the soak on the exact
    # WHY: runtime models verify just proved, instead of whichever default resolves.
    model_dir = derive_model_dir(info.get("models_dir", ""))
    if model_dir is not None and not env.get("BLAZINGTABLE_DECIDE_MODEL_DIR"):
        env["BLAZINGTABLE_DECIDE_MODEL_DIR"] = str(model_dir)
    if info.get("mlx_python") and not env.get("BLAZINGTABLE_DECIDE_PYTHON"):
        env["BLAZINGTABLE_DECIDE_PYTHON"] = str(info["mlx_python"])
    fast = os.environ.get("BLAZINGTABLE_SOAK_FAST", "1") not in ("0", "false", "no")

    with tempfile.TemporaryDirectory(prefix="bt_p25_soak_") as td:
        sess = AgentSession(Path(td) / "store", env)
        helper_pids: set = set()
        peak_rss_mb = 0.0
        wall_s = 0.0
        cull_resp: dict = {}
        warm_infer_before = -1
        warm_infer_after = -1
        model_start_ms = None
        try:
            st0 = result_of(sess.call("decisional.status", timeout=120))
            warm_infer_before = int(st0.get("warm_infer_count") or 0)
            check("soak_status_initial_model", st0.get("model_id") == MODEL_ID
                  and st0.get("warm_infer_count") == 0, json.dumps(st0)[:220])
            warm = result_of(sess.call("decisional.warm", timeout=900))
            st1 = result_of(sess.call("decisional.status", timeout=120))
            cold_ms = float(warm.get("cold_start_ms") or 0.0)
            check("soak_warm_resident", warm.get("running") is True and warm.get("resident") is True
                  and warm.get("model_id") == MODEL_ID and cold_ms > 0.0
                  and st1.get("warm_infer_count") == 0,
                  f"cold_start_ms={cold_ms} warm={json.dumps(warm)[:180]}")

            holder: dict = {}

            def do_cull() -> None:
                holder["resp"] = sess.call(
                    "shoot.cull",
                    {"path": str(corpus), "decisional": True, "fast": fast},
                    timeout=7200)
                holder["status"] = sess.call("decisional.status", timeout=120)

            t0 = time.perf_counter()
            worker = threading.Thread(target=do_cull, daemon=True)
            worker.start()
            while worker.is_alive():
                rss_mb, helpers = sample_tree(sess.proc.pid)
                peak_rss_mb = max(peak_rss_mb, rss_mb)
                helper_pids.update(helpers)
                worker.join(timeout=0.25)
            wall_s = time.perf_counter() - t0
            cull_resp = holder.get("resp") or {}
            warm_infer_after = int(result_of(holder.get("status") or {}).get("warm_infer_count") or -1)
            _rss, helpers = sample_tree(sess.proc.pid)
            helper_pids.update(helpers)
            peak_rss_mb = max(peak_rss_mb, _rss)
        finally:
            sess.close()

        check("soak_agent_exited", sess.proc.poll() is not None,
              f"rc={sess.proc.poll()}")
        orphans = [pid for pid in sorted(helper_pids) if pid_alive(pid)]
        check("soak_zero_orphan_decide_workers", not orphans,
              f"helpers_seen={sorted(helper_pids)} orphans={orphans}")

    delta = warm_infer_after - warm_infer_before if warm_infer_before >= 0 else -1
    check("soak_warm_infer_count_delta_100", delta == EXPECTED_FRAMES,
          f"before={warm_infer_before} after={warm_infer_after} delta={delta}")
    check("soak_peak_rss_bounded", 0.0 < peak_rss_mb <= MAX_PEAK_RSS_MB,
          f"peak_rss_mb={peak_rss_mb:.0f} bound={MAX_PEAK_RSS_MB:.0f}(no-sample-is-not-pass)")

    after = snapshot_corpus(corpus)
    check("soak_corpus_read_only_unchanged", after == before,
          f"before={len(before)} after={len(after)}")
    check("soak_no_new_sidecars_in_corpus",
          sidecar_relpaths(after) <= sidecar_relpaths(before),
          f"new={sorted(sidecar_relpaths(after) - sidecar_relpaths(before))}")

    if "_error" in cull_resp or "error" in cull_resp:
        check("soak_cull_rpc_ok", False,
              str(cull_resp.get("_error") or error_of(cull_resp))[:300])
        return
    doc = result_of(cull_resp)
    check("soak_cull_rpc_ok", bool(doc), json.dumps(cull_resp)[:200])
    if not doc:
        return
    model_start_ms = float((doc.get("pipeline") or {}).get("model_start_ms") or 0.0)
    probs = validate_soak_report(doc, expected_names)
    for category in ("envelope", "items", "finite", "ranges", "modes", "bursts", "pipeline"):
        check(f"soak_report_{category}_valid", not probs[category],
              "; ".join(probs[category][:3]) or "clean")
    pipe = doc.get("pipeline") or {}
    check("soak_pipeline_model_start_zero_when_warm",
          model_start_ms == 0.0, str(pipe))

    burst_count, winners, flags = compute_burst_stats(doc)
    photos_per_sec = EXPECTED_FRAMES / wall_s if wall_s > 0 else 0.0
    print("[INFO] soak metrics: "
          f"wall_s={wall_s:.2f} photos/s={photos_per_sec:.2f} "
          f"pipeline_wall_ms={pipe.get('wall_ms')} pipeline_photos_per_sec={pipe.get('photos_per_sec')} "
          f"model_start_ms={pipe.get('model_start_ms')} infer_total_ms={pipe.get('infer_total_ms')} "
          f"warm_infer_count_delta={delta} bursts={burst_count} "
          f"burst_winners={winners} flags={dict(flags)} peak_rss_mb={peak_rss_mb:.0f} "
          f"fast={fast} arw={arw_count}", flush=True)
    check("soak_metrics_reported", wall_s > 0 and photos_per_sec > 0 and burst_count > 0,
          f"wall_s={wall_s:.2f} bursts={burst_count}")


def main() -> int:
    test_selftest_validator()
    test_selftest_verify_parser()
    test_selftest_corpus_and_ps()
    test_selftest_serialize_wrap_shape()
    test_selftest_session_framing()
    run_live_soak()
    print(f"\nP25-3 100-ARW soak: {PASS} passed, {FAIL} failed, {len(SKIPS)} skipped", flush=True)
    if SKIPS:
        print("SKIPS: " + "; ".join(SKIPS), flush=True)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
