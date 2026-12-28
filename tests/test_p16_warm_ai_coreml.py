#!/usr/bin/env python3
"""Persistent Warm-AI Shoot Mode — real CoreML residency proofs (needs weights).

Everything here drives the shipped binary on real Apple Silicon CoreML models and
asserts observable outcomes:

  1. `blazingtable agent --serve` keeps the SAM 3.1 + BiRefNet v2 (and Ansel)
     models resident: frame 2..N add cache hits and ZERO extra loads.
  2. Warm and cold execution are bit-identical: `0 LSB` on every exported pixel,
     including the SAM 3.1 + BiRefNet v2 matte (`IoU 1.0`), through both the
     `agent --serve` kernel and the `render --session` warm daemon.
  3. `--ai-cache-mb` is a real Unified-Memory bound: a budget smaller than the
     resident set forces LRU eviction and a clean reload, and the reloaded
     pixels are still bit-identical to the unbounded run.
  4. `--ai-idle-sec` evicts a resident model once the TTL elapses and the next
     photo reloads it cleanly.
  5. `batch` prewarms the required models once and reports warm-AI telemetry in
     `--json`; its pixels match the cold CLI render exactly.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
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


def run(cmd, timeout=900, env=None):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                       timeout=timeout, env=env)
    return p.returncode, p.stdout, p.stderr


# WHY: these suites exercise only the six CoreML bundles; hs-decide-1-flash is MLX-served.
CORE_ML_MODEL_IDS = (
    "sam31",
    "birefnet_v2",
    "ansel_raw_denoise",
    "scunet_rgb_denoise",
    "realplksr_2x",
    "realplksr_4x",
)


def models_installed() -> bool:
    for mid in CORE_ML_MODEL_IDS:
        rc, _, _ = run([CLI, "models", "verify", "--model", mid, "--json"], timeout=120)
        if rc != 0:
            return False
    return True


class Session:
    def __init__(self, store: str, extra=(), env=None):
        self.proc = subprocess.Popen(
            [CLI, "agent", "--store", store, "--serve", *[str(x) for x in extra]],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env)
        self._id = 0

    def rpc(self, method: str, params=None):
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("agent --serve closed stdout: " + self.proc.stderr.read()[-400:])
        return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        return self.proc.stderr.read()


def make_dng(tmp: Path, name: str, w=480, h=360) -> Path:
    d = tmp / name
    r = btio.run_plain([GEN, d, str(w), str(h)])
    assert r.returncode == 0, r.stderr
    return d


def cache_of(resp: dict) -> dict:
    return ((resp.get("result") or {}).get("ai_cache")) or {}


def pixels_equal(a: Path, b: Path):
    if not (a.is_file() and b.is_file()):
        return False, "missing file"
    if btio.sha256_file(a) == btio.sha256_file(b):
        return True, "byte-identical"
    wa, ha, ca, sa = btio.png_pixels16(a)
    wb, hb, cb, sb = btio.png_pixels16(b)
    if (wa, ha, ca) != (wb, hb, cb):
        return False, f"{wa}x{ha}x{ca} vs {wb}x{hb}x{cb}"
    worst = 0
    for i in range(len(sa)):
        d = abs(sa[i] - sb[i])
        if d > worst:
            worst = d
    return worst == 0, f"max_lsb_diff={worst}"


# ---------------------------------------------------------------------------
# 1. agent --serve keeps SAM 3.1 + BiRefNet v2 resident
# ---------------------------------------------------------------------------
def test_agent_serve_warm_residency(tmp: Path) -> None:
    dngs = [make_dng(tmp, f"serve{i}.dng") for i in range(3)]
    store = str(tmp / "serve_store")
    s = Session(store, extra=("--ai-idle-sec", "900"))
    try:
        frames = []
        for i, dng in enumerate(dngs):
            r = s.rpc("doc.open", {"doc": f"d{i}", "path": str(dng)})
            check(f"serve_open_{i}", "error" not in r, json.dumps(r)[:200])
            r = s.rpc("grade.apply", {"doc": f"d{i}", "expect_head": "*",
                                      "ops": [{"op": "ai_mask", "params": {"mode": "subject"}}]})
            check(f"serve_grade_apply_{i}", "error" not in r, json.dumps(r)[:200])
            t0 = time.time()
            r = s.rpc("render", {"doc": f"d{i}", "output": {"format": "png", "bit_depth": 8}})
            wall_ms = (time.time() - t0) * 1000.0
            frames.append((r, wall_ms))
            check(f"serve_render_{i}", "error" not in r and (r.get("result") or {}).get("width", 0) > 0,
                  json.dumps(r)[:200])
        caches = [cache_of(r) for r, _ in frames]
        check("frame1_loads_sam_models", caches[0].get("loads", 0) >= 3,
              f"loads={caches[0].get('loads')} resident={caches[0].get('resident_models')}")
        check("frames_2_N_add_cache_hits",
              caches[1].get("hits", 0) > caches[0].get("hits", 0)
              and caches[2].get("hits", 0) > caches[1].get("hits", 0),
              f"hits={[c.get('hits') for c in caches]}")
        check("frames_2_N_zero_extra_loads",
              caches[1].get("loads") == caches[0].get("loads")
              and caches[2].get("loads") == caches[0].get("loads"),
              f"loads={[c.get('loads') for c in caches]}")
        check("models_stay_resident",
              caches[2].get("resident_models", 0) >= 3 and caches[2].get("resident_bytes", 0) > 0,
              f"resident={caches[2].get('resident_models')} bytes={caches[2].get('resident_bytes')}")
        check("no_eviction_within_budget", caches[2].get("evictions", 0) == 0,
              f"evictions={caches[2].get('evictions')}")
        check("warm_residency_bounded_rss",
              0 < caches[2].get("peak_rss_mb", 0) < 4096, f"peak_rss={caches[2].get('peak_rss_mb')}")
        print("   per-frame wall ms: " + ", ".join(f"{w:.0f}" for _, w in frames), flush=True)
        # Same photo + same commit rendered twice inside one session must give
        # the exact same pixels (the warm model cannot change the result).
        r1 = s.rpc("render", {"doc": "d0", "output": {"format": "png", "bit_depth": 8}})
        r2 = s.rpc("render", {"doc": "d0", "output": {"format": "png", "bit_depth": 8,
                                                     "quality": 0.9}})
        check("warm_repeat_render_same_pixels",
              (r1.get("result") or {}).get("pixels_sha256")
              == (frames[0][0].get("result") or {}).get("pixels_sha256"),
              f"{r1.get('result', {}).get('pixels_sha256')} vs "
              f"{frames[0][0].get('result', {}).get('pixels_sha256')}")
    finally:
        err = s.close()
        check("serve_session_clean_exit", s.proc.returncode == 0,
              f"rc={s.proc.returncode} {err[-200:]}")


# ---------------------------------------------------------------------------
# 2. Cold vs warm bit parity through the warm render daemon
# ---------------------------------------------------------------------------
def test_render_session_parity(tmp: Path) -> None:
    dng = make_dng(tmp, "parity.dng", 640, 480)

    # Cold: two independent processes, no warm session.
    cold_png, cold_mask = tmp / "cold.png", tmp / "cold_mask.png"
    rc, out, err = run([CLI, "render", dng, cold_png, "--out-ext", "png", "--bpp", "8",
                        "--ai-mask", "subject", "--ai-mask-out", cold_mask,
                        "--overwrite", "--log-json"])
    check("cold_mask_render", rc == 0 and cold_png.is_file() and cold_mask.is_file(),
          err[-200:])
    cold_cache = (json.loads(out).get("ai_cache") or {}) if rc == 0 else {}
    check("cold_render_loads_models", cold_cache.get("loads", 0) >= 3,
          f"loads={cold_cache.get('loads')}")

    dng2 = make_dng(tmp, "parity2.dng", 640, 480)
    cold2_png, cold2_mask = tmp / "cold2.png", tmp / "cold2_mask.png"
    rc, _, err = run([CLI, "render", dng2, cold2_png, "--out-ext", "png", "--bpp", "8",
                      "--ai-mask", "subject", "--ai-mask-out", cold2_mask,
                      "--overwrite", "--log-json"])
    check("cold_second_mask_render", rc == 0 and cold2_png.is_file() and cold2_mask.is_file(),
          err[-200:])

    session = f"p16warm-{os.getpid()}"
    try:
        warm_png, warm_mask = tmp / "warm.png", tmp / "warm_mask.png"
        rc, out, err = run([CLI, "render", dng, warm_png, "--out-ext", "png", "--bpp", "8",
                            "--ai-mask", "subject", "--ai-mask-out", warm_mask,
                            "--session", session, "--overwrite", "--log-json"], timeout=900)
        doc = json.loads(out) if rc == 0 else {}
        check("warm_session_mask_render", rc == 0 and warm_png.is_file(),
              f"rc={rc} {out[:200]} {err[-200:]}")
        check("warm_first_frame_reports_ai_cache",
              "ai_cache" in doc and doc.get("session_warm") is True, out[:200])
        # Second frame: the daemon process is already warm, so the models are
        # cache hits, the pixels must not move by a single LSB.
        warm2_png, warm2_mask = tmp / "warm2.png", tmp / "warm2_mask.png"
        rc2, out2, err2 = run([CLI, "render", dng2, warm2_png, "--out-ext", "png", "--bpp", "8",
                               "--ai-mask", "subject", "--ai-mask-out", warm2_mask,
                               "--session", session, "--overwrite", "--log-json"], timeout=900)
        doc2 = json.loads(out2) if rc2 == 0 else {}
        cache2 = (doc2.get("ai_cache") or {})
        cache1 = (doc.get("ai_cache") or {})
        # Frame 2 runs in the same daemon process: no model may be loaded again
        # and the resident set must still hold the SAM 3.1 + BiRefNet v2 models.
        check("warm_second_frame_no_reload",
              rc2 == 0 and cache2.get("loads") == cache1.get("loads")
              and cache2.get("resident_models", 0) >= 3 and cache2.get("hits", 0) >= 3,
              f"loads={cache1.get('loads')}->{cache2.get('loads')} "
              f"resident={cache2.get('resident_models')} hits={cache2.get('hits')}")
        ok, detail = pixels_equal(cold_png, warm_png)
        check("cold_vs_warm_pixels_0lsb", ok, detail)
        ok, detail = pixels_equal(cold2_png, warm2_png)
        check("cold_vs_warm_second_frame_0lsb", ok, detail)
        # The exported SAM 3.1 + BiRefNet v2 matte must be identical too:
        # IoU 1.0 on the binary mask and zero LSB difference on every sample.
        ok, detail = pixels_equal(cold_mask, warm_mask)
        check("cold_vs_warm_mask_0lsb_iou1", ok, detail)
        ok, detail = pixels_equal(cold2_mask, warm2_mask)
        check("cold_vs_warm_mask_second_frame_0lsb", ok, detail)
    finally:
        run([CLI, "render", "--daemon-stop", "--session", session], timeout=60)

    # Ansel (ai_raw_denoise) cold vs warm through the same warm daemon.
    session2 = f"p16ansel-{os.getpid()}"
    try:
        cold_a = tmp / "cold_ansel.png"
        rc, out, err = run([CLI, "render", dng, cold_a, "--out-ext", "png", "--bpp", "8",
                            "--ai-raw-denoise", "0.8", "--ai-raw-blend", "1.0",
                            "--overwrite", "--log-json"])
        cold_ac = (json.loads(out).get("ai_cache") or {}) if rc == 0 else {}
        check("cold_ansel_render", rc == 0 and cold_a.is_file() and cold_ac.get("loads", 0) >= 1,
              f"rc={rc} loads={cold_ac.get('loads')} {err[-200:]}")
        warm_a = tmp / "warm_ansel.png"
        rc, out, err = run([CLI, "render", dng, warm_a, "--out-ext", "png", "--bpp", "8",
                            "--ai-raw-denoise", "0.8", "--ai-raw-blend", "1.0",
                            "--session", session2, "--overwrite", "--log-json"], timeout=900)
        warm_ac = (json.loads(out).get("ai_cache") or {}) if rc == 0 else {}
        check("warm_ansel_render", rc == 0 and warm_a.is_file(), f"rc={rc} {err[-200:]}")
        ok, detail = pixels_equal(cold_a, warm_a)
        check("cold_vs_warm_ansel_0lsb", ok, detail)
        warm_a2 = tmp / "warm_ansel2.png"
        rc, out, err = run([CLI, "render", dng, warm_a2, "--out-ext", "png", "--bpp", "8",
                            "--ai-raw-denoise", "0.8", "--ai-raw-blend", "1.0",
                            "--session", session2, "--overwrite", "--log-json"], timeout=900)
        ac2 = (json.loads(out).get("ai_cache") or {}) if rc == 0 else {}
        ansel_models = [m for m in ac2.get("models", [])
                        if m.get("model_id") == "ansel_raw_denoise"]
        check("warm_ansel_second_frame_no_reload",
              rc == 0 and ac2.get("loads") == warm_ac.get("loads")
              and ac2.get("resident_models", 0) >= 1 and bool(ansel_models),
              f"loads={warm_ac.get('loads')}->{ac2.get('loads')} "
              f"resident={ac2.get('resident_models')} hits={ac2.get('hits')}")
        ok, detail = pixels_equal(cold_a, warm_a2)
        check("cold_vs_warm_ansel_second_frame_0lsb", ok, detail)
    finally:
        run([CLI, "render", "--daemon-stop", "--session", session2], timeout=60)


# ---------------------------------------------------------------------------
# 3. Forced LRU eviction under a tight budget (clean reload, same pixels)
# ---------------------------------------------------------------------------
def test_forced_lru_eviction(tmp: Path) -> None:
    dngs = [make_dng(tmp, f"lru{i}.dng") for i in range(2)]
    ops = [{"op": "ai_mask", "params": {"mode": "subject"}}]

    def session_run(store: str, extra=()):
        s = Session(store, extra=extra)
        results = []
        try:
            for i, dng in enumerate(dngs):
                s.rpc("doc.open", {"doc": f"l{i}", "path": str(dng)})
                s.rpc("grade.apply", {"doc": f"l{i}", "expect_head": "*", "ops": ops})
                r = s.rpc("render", {"doc": f"l{i}", "output": {"format": "png", "bit_depth": 8}})
                results.append(r)
        finally:
            s.close()
        return results

    free = session_run(str(tmp / "lru_free"))
    tiny = session_run(str(tmp / "lru_tiny"), extra=("--ai-cache-mb", "200"))
    for i, (a, b) in enumerate(zip(free, tiny)):
        sa = (a.get("result") or {}).get("pixels_sha256")
        sb = (b.get("result") or {}).get("pixels_sha256")
        check(f"lru_frame{i}_pixels_identical_to_unbounded", bool(sa) and sa == sb, f"{sa} vs {sb}")

    tiny_cache = cache_of(tiny[-1])
    free_cache = cache_of(free[-1])
    check("tight_budget_forces_lru_eviction", tiny_cache.get("evictions_lru", 0) > 0,
          f"lru={tiny_cache.get('evictions_lru')} evictions={tiny_cache.get('evictions')}")
    check("tight_budget_reloads_evicted_model",
          tiny_cache.get("loads", 0) > free_cache.get("loads", 0),
          f"tiny_loads={tiny_cache.get('loads')} free_loads={free_cache.get('loads')}")
    # The Unified-Memory budget is a hard cap: the resident set must fit inside
    # it after eviction (a pinned in-flight model may overshoot transiently).
    check("tight_budget_is_a_hard_cap",
          tiny_cache.get("budget_bytes") == 200 * 1024 * 1024
          and tiny_cache.get("resident_bytes", 0) <= tiny_cache.get("budget_bytes", 0)
          and tiny_cache.get("over_budget") is False,
          f"resident={tiny_cache.get('resident_bytes')} budget={tiny_cache.get('budget_bytes')} "
          f"over={tiny_cache.get('over_budget')}")
    check("unbounded_session_keeps_every_model",
          free_cache.get("evictions", 0) == 0 and free_cache.get("resident_models", 0) >= 3,
          f"resident={free_cache.get('resident_models')} evictions={free_cache.get('evictions')}")


# ---------------------------------------------------------------------------
# 4. Idle TTL eviction
# ---------------------------------------------------------------------------
def test_idle_ttl_eviction(tmp: Path) -> None:
    store = str(tmp / "ttl_store")
    s = Session(store, extra=("--ai-idle-sec", "1"))
    try:
        r = s.rpc("ai.prewarm", {"models": ["ansel_raw_denoise"]})
        cache = cache_of(r)
        check("prewarm_makes_model_resident",
              cache.get("resident_models") == 1 and cache.get("loads") == 1,
              f"resident={cache.get('resident_models')} loads={cache.get('loads')}")
        s.rpc("ai.cache_status", {})
        time.sleep(1.6)
        r = s.rpc("ai.cache_status", {})
        cache = cache_of(r)
        check("idle_ttl_evicts_resident_model",
              cache.get("resident_models") == 0 and cache.get("evictions_idle", 0) >= 1,
              f"resident={cache.get('resident_models')} idle_evictions={cache.get('evictions_idle')}")
        check("idle_ttl_between_uses_is_within_ttl",
              cache.get("evictions_explicit", 0) == 0, json.dumps(cache)[:200])
        # A reload after idle eviction is clean: the model comes back and the
        # next photo still renders.
        r = s.rpc("ai.prewarm", {"models": ["ansel_raw_denoise"]})
        cache = cache_of(r)
        check("reload_after_idle_eviction",
              cache.get("resident_models") == 1 and cache.get("loads") == 2,
              f"resident={cache.get('resident_models')} loads={cache.get('loads')}")
    finally:
        err = s.close()
        check("ttl_session_clean_exit", s.proc.returncode == 0, f"rc={s.proc.returncode} {err[-200:]}")

    # --ai-idle-sec 0 disables idle eviction entirely.
    s2 = Session(str(tmp / "ttl_off"), extra=("--ai-idle-sec", "0"))
    try:
        s2.rpc("ai.prewarm", {"models": ["ansel_raw_denoise"]})
        time.sleep(1.2)
        cache = cache_of(s2.rpc("ai.cache_status", {}))
        check("idle_ttl_zero_never_evicts",
              cache.get("resident_models") == 1 and cache.get("evictions_idle") == 0,
              f"resident={cache.get('resident_models')} idle={cache.get('evictions_idle')}")
    finally:
        s2.close()


# ---------------------------------------------------------------------------
# 5. batch prewarms once and matches the cold CLI render
# ---------------------------------------------------------------------------
def test_batch_warm_ai(tmp: Path) -> None:
    dngs = [make_dng(tmp, f"batch{i}.dng", 640, 480) for i in range(3)]
    ops = [{"op": "ai_mask", "params": {"mode": "subject"}}]
    for dng in dngs:
        btio.write_btgrade(Path(str(dng) + ".btgrade"), ops)
    outdir = tmp / "batch_out"
    outdir.mkdir()

    rc, out, err = run([CLI, "batch", *[str(d) for d in dngs], str(outdir), "--parallel", "1",
                        "--out-ext", "png", "--bpp", "8", "--json"], timeout=1200)
    rep = json.loads(out) if rc == 0 else {}
    cache = rep.get("ai_cache") or {}
    check("batch_ai_ok", rc == 0 and rep.get("photos_ok") == 3, f"rc={rc} {err[-300:]}")
    check("batch_prewarms_once", cache.get("loads", 0) >= 3, f"loads={cache.get('loads')}")
    check("batch_reuses_warm_models", cache.get("hits", 0) > 0,
          f"hits={cache.get('hits')} loads={cache.get('loads')}")
    check("batch_models_resident", cache.get("resident_models", 0) >= 3,
          f"resident={cache.get('resident_models')}")

    # Cold reference: one fresh CLI process per photo with the same declarative ops.
    spec = btio.write_edit_json(tmp / "batch_ops.json", ops)
    for i, dng in enumerate(dngs):
        cold = tmp / f"cold_batch_{i}.png"
        rc, _, err = run([CLI, "render", dng, cold, "--edit-json", spec, "--out-ext", "png",
                          "--bpp", "8", "--overwrite", "--no-grade-autoload"], timeout=900)
        hot = outdir / (dng.stem + ".png")
        ok, detail = pixels_equal(cold, hot)
        check(f"batch_frame{i}_matches_cold_render", rc == 0 and ok, detail)

    mixed = [make_dng(tmp, f"mix{scale}x.dng", 256, 256) for scale in (2, 4)]
    for dng, scale in zip(mixed, (2, 4)):
        btio.write_btgrade(Path(str(dng) + ".btgrade"),
                           [{"op": "ai_upscale", "params": {"scale": scale}}])
    mixed_out = tmp / "mixed_batch_out"
    mixed_out.mkdir()
    rc, out, err = run([CLI, "batch", *mixed, mixed_out, "--parallel", "1",
                        "--out-ext", "png", "--bpp", "8", "--json"], timeout=1200)
    rep = json.loads(out) if rc == 0 else {}
    cache = rep.get("ai_cache") or {}
    check("batch_mixed_upscale_prewarmed",
          rc == 0 and rep.get("photos_ok") == 2 and cache.get("loads") == 2
          and cache.get("hits", 0) >= 2 and cache.get("resident_models", 0) >= 2,
          f"rc={rc} photos={rep.get('photos_ok')} cache={cache} {err[-300:]}")


def test_idle_ttl_direct_acquire_without_status(tmp: Path) -> None:
    dngs = [make_dng(tmp, f"ttl_direct{i}.dng") for i in range(2)]
    s = Session(str(tmp / "ttl_direct_store"), extra=("--ai-idle-sec", "1"))
    try:
        denoise = {"op": "ai_raw_denoise", "params": {"strength": 0.8, "blend": 1.0}}
        for i, dng in enumerate(dngs):
            doc = f"td{i}"
            opened = s.rpc("doc.open", {"doc": doc, "path": str(dng)})
            check(f"ttl_direct_open_{i}", "error" not in opened, json.dumps(opened)[:200])
            ops = ([{"op": "exposure", "params": {"ev": 0.25}}] if i else []) + [denoise]
            applied = s.rpc("grade.apply", {"doc": doc, "expect_head": "*", "ops": ops})
            check(f"ttl_direct_apply_{i}", "error" not in applied, json.dumps(applied)[:200])
            r = s.rpc("render", {"doc": doc, "output": {"format": "png", "bit_depth": 8}})
            check(f"ttl_direct_render_{i}", "error" not in r and (r.get("result") or {}).get("width", 0) > 0, json.dumps(r)[:200])
            cache = cache_of(r)
            if i == 0:
                check("ttl_direct_initial_load", cache.get("loads") == 1 and cache.get("evictions_idle") == 0, json.dumps(cache))
                time.sleep(1.6)
            else:
                check("ttl_direct_expired_reloads", cache.get("evictions_idle", 0) >= 1 and cache.get("loads") == 2 and cache.get("hits") == 0, json.dumps(cache))
    finally:
        s.close()


def test_oversized_single_model_evicts_on_lease_drop(tmp: Path) -> None:
    dng = make_dng(tmp, "oversize.dng")
    cold, warm = tmp / "cold_oversize.png", tmp / "warm_oversize.png"
    rc, _, err = run([CLI, "render", dng, cold, "--out-ext", "png", "--bpp", "8",
                      "--ai-raw-denoise", "0.8", "--ai-raw-blend", "1.0", "--overwrite"])
    check("oversize_cold_render", rc == 0 and cold.is_file(), f"rc={rc} {err[-200:]}")
    s = Session(str(tmp / "oversize_store"), extra=("--ai-cache-mb", "1"))
    try:
        r = s.rpc("doc.open", {"doc": "ov0", "path": str(dng)})
        check("oversize_open", "error" not in r, json.dumps(r)[:200])
        r = s.rpc("grade.apply", {"doc": "ov0", "expect_head": "*", "ops": [
            {"op": "ai_raw_denoise", "params": {"strength": 0.8, "blend": 1.0}}]})
        check("oversize_apply", "error" not in r, json.dumps(r)[:200])
        r = s.rpc("render", {"doc": "ov0", "out_path": str(warm),
                             "output": {"format": "png", "bit_depth": 8}})
        check("oversize_render", "error" not in r and (r.get("result") or {}).get("width", 0) > 0, json.dumps(r)[:200])
        ok, detail = pixels_equal(cold, warm)
        check("oversize_cold_warm_0lsb", ok, detail)
        cache = cache_of(r)
        check("oversize_evicts_on_lease_drop", cache.get("over_budget") is False
              and cache.get("resident_models") == 0
              and cache.get("resident_bytes", float("inf")) <= cache.get("budget_bytes", 0)
              and cache.get("evictions_lru", 0) >= 1, json.dumps(cache))
    finally:
        s.close()


def test_exif_orientation_ai_mask_alignment(tmp: Path) -> None:
    # Precompute the upright image once; every sensor raster is a permutation.
    import math
    import struct
    from test_p16_wave2_oracles import write_tiff_rgb16

    uw, uh = 640, 480
    upright = []
    for y in range(uh):
        for x in range(uw):
            dx, dy = (x - 0.27 * uw) / 77, (y - 0.30 * uh) / 77
            r2 = dx * dx + dy * dy
            if r2 <= 1:
                z = math.sqrt(1 - r2)
                light = max(0, -0.35 * dx - 0.45 * dy + 0.82 * z)
                shine = math.exp(-((dx + 0.35) ** 2 + (dy + 0.4) ** 2) / 0.035)
                upright.append(tuple(min(65535, int(base + scale * light + 14000 * shine))
                                     for base, scale in ((22000, 38000), (8500, 26000), (4000, 16000))))
            else:
                gradient = int(1200 * x / uw + 800 * y / uh)
                upright.append((5000 + gradient, 7000 + gradient, 9500 + gradient))

    session = f"p16exif-{os.getpid()}"
    masks = {}
    try:
        for orient in (1, 3, 6, 8):
            sw, sh = (uw, uh) if orient in (1, 3) else (uh, uw)
            def scene(sx, sy):
                if orient == 1:
                    x, y = sx, sy
                elif orient == 3:
                    x, y = uw - 1 - sx, uh - 1 - sy
                elif orient == 6:
                    x, y = uw - 1 - sy, sx
                else:
                    x, y = sy, uh - 1 - sx
                return upright[y * uw + x]
            src = write_tiff_rgb16(tmp / f"exif_ai_{orient}.tif", sw, sh, scene, orient)
            out, mask = tmp / f"exif_ai_{orient}.png", tmp / f"exif_mask_{orient}.png"
            rc, stdout, err = run([CLI, "render", src, out, "--width", str(uw),
                                   "--out-ext", "png", "--bpp", "8", "--ai-mask", "subject",
                                   "--ai-mask-out", mask, "--session", session, "--overwrite", "--log-json"])
            ok = rc == 0 and out.is_file() and mask.is_file()
            check(f"exif_ai_{orient}_renders", ok, f"rc={rc} {stdout[:200]} {err[-200:]}")
            if not ok:
                continue
            ow, oh = struct.unpack(">II", out.read_bytes()[16:24])
            mw, mh, ch, pixels = btio.png_pixels16(mask)
            check(f"exif_ai_{orient}_dimensions", (ow, oh) == (uw, uh) and (mw, mh) == (uw, uh),
                  f"rgb={ow}x{oh} mask={mw}x{mh}")
            if (mw, mh) != (uw, uh):
                continue
            fg = {i for i in range(mw * mh) if pixels[i * ch] > 32767}
            frac = len(fg) / (mw * mh)
            cx = sum(i % mw for i in fg) / len(fg) / (mw - 1) if fg else 0
            cy = sum(i // mw for i in fg) / len(fg) / (mh - 1) if fg else 0
            masks[orient] = (fg, cx, cy)
            iou = len(fg & masks[1][0]) / len(fg | masks[1][0]) if 1 in masks and fg | masks[1][0] else 0
            detail = f"fg_frac={frac:.6f} centroid=({cx:.6f},{cy:.6f}) IoU={iou:.6f}"
            check(f"exif_ai_{orient}_localized", 0.01 <= frac <= 0.50 and 0.08 <= cx <= 0.48 and 0.08 <= cy <= 0.52, detail)
            if orient != 1:
                base = masks.get(1)
                check(f"exif_ai_{orient}_alignment", base is not None and iou >= 0.85
                      and abs(cx - base[1]) < 0.04 and abs(cy - base[2]) < 0.04, detail)
    finally:
        run([CLI, "render", "--daemon-stop", "--session", session])


def main() -> int:
    if not models_installed():
        print("[FAIL] CoreML models are not installed: run 'blazingtable models install'",
              flush=True)
        print("P16_WARM_AI_COREML pass=0 fail=1")
        return 1
    os.environ["BLAZINGTABLE_FEATURE_CACHE"] = "0"
    with tempfile.TemporaryDirectory(prefix="bt_p16_warm_coreml_") as td:
        tmp = Path(td)
        test_agent_serve_warm_residency(tmp)
        test_render_session_parity(tmp)
        test_forced_lru_eviction(tmp)
        test_idle_ttl_eviction(tmp)
        test_idle_ttl_direct_acquire_without_status(tmp)
        test_oversized_single_model_evicts_on_lease_drop(tmp)
        test_batch_warm_ai(tmp)
        test_exif_orientation_ai_mask_alignment(tmp)
    print(f"P16_WARM_AI_COREML pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
