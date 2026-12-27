#!/usr/bin/env python3
"""P19 Track A — pre-ingest neural feature cache (`.btcache/` for SAM 3.1 + BiRefNet v2).

CI-safe store contract proofs (no model weights required):
  * content-addressed SHA-256 key derivation is deterministic and invalidates on
    changed pixels, EXIF-normalized orientation and encoder version;
  * round-trip put/get, bounded LRU byte-budget eviction, `evict_all`, full
    `verify_and_repair`, disabled-cache behaviour and corrupt payload/header recovery;
  * entries and `cache status` JSON carry zero absolute local paths;
  * `blazingtable agent --describe` publishes `ai.cache_precompute`,
    `ai.cache_status` and `ai.cache_evict`.

Real-model proofs (run whenever the installed `sam31` + `birefnet_v2` weights exist):
  * cold render populates `.btcache/` (FPN + global `const_762` + BiRefNet matte);
  * warm fresh-process render hits disk (`mask_disk_cache_hit`, `mask_birefnet_disk_cache_hit`,
    `mask_image_encoder_ms == 0`, `mask_birefnet_ms == 0`) with warm disk load < 35 ms;
  * warm matte IoU vs live FP16 encode >= 0.999 (observed bit-exact);
  * corrupt entry auto-deletes and falls back to a live encode, then heals on disk;
  * a second distinct frame misses and adds entries (key invalidation);
  * `ai.cache_precompute` pre-ingests a frame through the open document and warms a
    subsequent render.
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


def run(cmd, timeout: int = 900, env=None):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                       timeout=timeout, env=env)
    return p.returncode, p.stdout, p.stderr


def json_strict(text: str, label: str):
    """Strictly parses a CLI JSON payload; a malformed payload fails the suite.

    Never degrades to `{}`: swallowing the exception would report the missing
    field as "not implemented" instead of "the binary emitted non-JSON".
    """
    try:
        return json.loads(text)
    except Exception as exc:  # noqa: BLE001 - the payload + exception ARE the detail
        check(f"{label}_json_payload_parses", False,
              f"{type(exc).__name__}: {exc} | payload={text[:200]!r}")
        return {}


def model_root() -> Path:
    env_dir = os.environ.get("BLAZINGTABLE_MODELS")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".local" / "share" / "blazingtable" / "models"


def sam_weights_installed() -> bool:
    root = model_root()
    return (
        (root / "sam31" / "SAM3.1_ImageEncoder_FP16.mlmodelc").is_dir()
        and (root / "sam31" / "SAM3.1_Detector_FP16.mlmodelc").is_dir()
        and (root / "sam31" / "SAM3.1_TextEncoder_FP16.mlmodelc").is_dir()
        and (root / "sam31" / "bpe_simple_vocab_16e6.txt.gz").is_file()
        and (root / "birefnet_v2" / "birefnet_v2_lite_1024_fp16.mlmodelc").is_dir()
    )


def cache_entries(cache_dir: Path) -> list[Path]:
    return sorted(p for p in cache_dir.glob("*.btf") if p.is_file()) if cache_dir.exists() else []


def mask_iou(a: list[int], b: list[int]) -> tuple[float, int]:
    if len(a) != len(b):
        return 0.0, max(len(a), len(b))
    inter = union = diff = 0
    for x, y in zip(a, b):
        ax = x >= 32768
        bx = y >= 32768
        if ax and bx:
            inter += 1
        if ax or bx:
            union += 1
        if x != y:
            diff += 1
    return (1.0 if union == 0 else inter / union), diff


def test_store_contract(tmp: Path) -> None:
    cache_dir = tmp / "contract_cache"
    env = dict(os.environ,
               BLAZINGTABLE_BTCACHE_DIR=str(cache_dir),
               BLAZINGTABLE_BTCACHE_BUDGET_MB="2")
    rc, out, err = run([CLI, "cache", "selftest", "--json"], timeout=120, env=env)
    doc = json_strict(out, "cache_selftest")
    checks = doc.get("checks") or []
    failed = [c for c in checks if not c.get("ok")]
    check("store_selftest_passes_all_checks",
          rc == 0 and len(checks) >= 17 and not failed and doc.get("failed_count") == 0,
          f"rc={rc} passed={doc.get('passed_count')} failed={doc.get('failed_count')} {failed[:2]} {err[-160:]}")
    names = {c.get("name") for c in checks}
    for required in (
        "make_key_deterministic",
        "key_invalidates_encoder_version",
        "key_invalidates_frame_pixels",
        "roundtrip_put_get",
        "corrupt_payload_crc_recovery",
        "corrupt_header_recovery",
        "lru_budget_evicts_oldest",
        "evict_all_clears_store",
        "verify_repair_removes_corrupt",
        "entry_has_no_absolute_path",
    ):
        check(f"store_selftest_covers_{required}", required in names)

    rc, out, err = run([CLI, "cache", "status", "--json"], env=env)
    st = json_strict(out, "cache_status")
    fc = st.get("feature_cache") or {}
    check("cache_status_budget_env_override",
          rc == 0 and st.get("ok") is True and fc.get("budget_bytes") == 2 * 1024 * 1024,
          f"rc={rc} {json.dumps(fc)[:200]} {err[-160:]}")
    check("cache_status_is_privacy_clean",
          str(cache_dir) not in out and str(tmp) not in out and "codec" in fc,
          out[:200])
    check("cache_status_starts_empty", fc.get("entries") == 0 and fc.get("bytes") == 0,
          json.dumps(fc)[:160])

    dis_env = dict(env, BLAZINGTABLE_FEATURE_CACHE="0")
    rc, out, err = run([CLI, "cache", "status", "--json"], env=dis_env)
    fc_dis = (json_strict(out, "cache_status_disabled").get("feature_cache") or {})
    check("cache_disable_env_flag", rc == 0 and fc_dis.get("enabled") is False,
          out[:200])

    rc, out, err = run([CLI, "cache", "evict", "--all", "--json"], env=env)
    ev = json_strict(out, "cache_evict_all")
    check("cache_evict_all_cli", rc == 0 and ev.get("ok") is True and ev.get("evicted") == 0,
          out[:200])

    rc, out, err = run([CLI, "cache", "verify", "--json"], env=env)
    vr = json_strict(out, "cache_verify")
    check("cache_verify_cli", rc == 0 and vr.get("ok") is True and vr.get("corrupt_removed") == 0,
          out[:200])


def test_describe_and_rpc_surface(tmp: Path) -> None:
    rc, out, err = run([CLI, "agent", "--describe"], timeout=60)
    doc = json_strict(out, "agent_describe")
    methods = {m.get("method"): m for m in doc.get("methods", [])}
    for name in ("ai.cache_precompute", "ai.cache_status", "ai.cache_evict"):
        check(f"describe_lists_{name.replace('.', '_')}", name in methods, f"rc={rc} {err[-160:]}")
    if "ai.cache_precompute" in methods:
        fields = methods["ai.cache_precompute"].get("fields") or {}
        check("ai_cache_precompute_fields",
              set(fields) == {"doc", "branch", "commit", "masks", "width", "height"},
              json.dumps(sorted(fields))[:200])
    if "ai.cache_evict" in methods:
        fields = methods["ai.cache_evict"].get("fields") or {}
        check("ai_cache_evict_fields",
              set(fields) == {"doc", "budget_mb", "all"},
              json.dumps(sorted(fields))[:200])

    store = str(tmp / "rpc_store")
    cache_dir = tmp / "rpc_cache"
    env = dict(os.environ, BLAZINGTABLE_BTCACHE_DIR=str(cache_dir))
    rc, out, err = run([CLI, "agent", "--store", store, "--rpc",
                        '{"jsonrpc":"2.0","id":1,"method":"ai.cache_status","params":{}}'],
                       timeout=60, env=env)
    res = (json_strict(out, "rpc_cache_status").get("result") or {})
    check("rpc_ai_cache_status_reports_feature_cache",
          rc == 0 and "feature_cache" in res and "ai_cache" in res,
          out[:240])
    rc, out, err = run([CLI, "agent", "--store", store, "--rpc",
                        '{"jsonrpc":"2.0","id":2,"method":"ai.cache_evict","params":{"all":true}}'],
                       timeout=60, env=env)
    res = (json_strict(out, "rpc_cache_evict").get("result") or {})
    check("rpc_ai_cache_evict_all", rc == 0 and res.get("evicted") == 0 and "feature_cache" in res,
          out[:240])


def render_mask(src: Path, out_png: Path, mask_png: Path, cache_dir: Path,
                env_extra: dict | None = None, vp=("1024", "683")):
    env = dict(os.environ, BLAZINGTABLE_BTCACHE_DIR=str(cache_dir))
    if env_extra:
        env.update(env_extra)
    rc, out, err = run([CLI, "render", str(src), str(out_png), "--overwrite",
                        "--no-grade-autoload", "--vp", f"{vp[0]}x{vp[1]}",
                        "--ai-mask", "subject", "--ai-mask-out", str(mask_png),
                        "--log-json"], timeout=900, env=env)
    doc = json_strict(out, "render_mask")
    return rc, doc, err


def test_real_feature_cache(tmp: Path) -> None:
    frame_a = tmp / "frame_a.dng"
    frame_b = tmp / "frame_b.dng"
    rc, _, err = run([GEN, frame_a, "512", "384"], timeout=180)
    rc2, _, err2 = run([GEN, frame_b, "640", "480"], timeout=180)
    check("generated_distinct_dng_frames", rc == 0 and rc2 == 0 and frame_a.is_file() and frame_b.is_file(),
          f"rc={rc} rc2={rc2} {err[-120:]} {err2[-120:]}")

    cache_dir = tmp / "real_cache"
    out_dir = tmp / "real_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_cold = time.perf_counter()
    rc, cold, err = render_mask(frame_a, out_dir / "cold.png", out_dir / "cold_mask.png", cache_dir)
    cold_wall = (time.perf_counter() - t_cold) * 1000.0
    ai_cold = cold.get("ai") or {}
    entries_after_cold = cache_entries(cache_dir)
    check("cold_render_ok",
          rc == 0 and cold.get("ok") is True and cold.get("audit", {}).get("nan_count") == 0,
          f"rc={rc} {err[-200:]}")
    check("cold_render_live_encode_populates_cache",
          ai_cold.get("mask_disk_cache_hit") is False
          and float(ai_cold.get("mask_image_encoder_ms", 0.0)) > 0.0
          and float(ai_cold.get("mask_birefnet_ms", 0.0)) > 0.0
          and len(entries_after_cold) >= 3,
          f"enc={ai_cold.get('mask_image_encoder_ms')} biref={ai_cold.get('mask_birefnet_ms')} "
          f"entries={len(entries_after_cold)} mask_ms={ai_cold.get('mask_ms')} wall_ms={cold_wall:.1f}")
    check("cold_cache_entries_are_fpn_const_biref",
          sum(p.stat().st_size for p in entries_after_cold) > 54 * 1024 * 1024,
          f"bytes={sum(p.stat().st_size for p in entries_after_cold)}")

    rc, warm, err = render_mask(frame_a, out_dir / "warm.png", out_dir / "warm_mask.png", cache_dir)
    ai_warm = warm.get("ai") or {}
    check("warm_render_hits_disk_cache",
          rc == 0 and warm.get("ok") is True
          and ai_warm.get("mask_disk_cache_hit") is True
          and ai_warm.get("mask_birefnet_disk_cache_hit") is True
          and float(ai_warm.get("mask_image_encoder_ms", 1.0)) == 0.0
          and float(ai_warm.get("mask_birefnet_ms", 1.0)) == 0.0,
          f"rc={rc} hit={ai_warm.get('mask_disk_cache_hit')} biref_hit={ai_warm.get('mask_birefnet_disk_cache_hit')} "
          f"enc={ai_warm.get('mask_image_encoder_ms')} biref={ai_warm.get('mask_birefnet_ms')} {err[-160:]}")

    rc, warm2, err = render_mask(frame_a, out_dir / "warm2.png", out_dir / "warm2_mask.png", cache_dir)
    ai_warm2 = warm2.get("ai") or {}
    load_ms_1 = float(ai_warm.get("mask_disk_load_ms", 1e9))
    load_ms_2 = float(ai_warm2.get("mask_disk_load_ms", 1e9))
    check("warm_disk_load_under_35ms", rc == 0 and min(load_ms_1, load_ms_2) < 35.0,
          f"warm_load_ms={load_ms_1:.2f} warm2_load_ms={load_ms_2:.2f}")
    check("warm_total_mask_faster_than_cold",
          rc == 0 and float(ai_warm2.get("mask_ms", 1e9)) < float(ai_cold.get("mask_ms", 0.0)) * 0.5,
          f"cold_mask_ms={ai_cold.get('mask_ms')} warm_mask_ms={ai_warm2.get('mask_ms')}")
    check("warm_render_ai_telemetry_consistent",
          all(k in ai_warm2 for k in ("mask_disk_cache_hit", "mask_birefnet_disk_cache_hit", "mask_disk_load_ms"))
          and float(ai_warm2.get("mask_ms", 0.0))
          >= float(ai_warm2.get("mask_image_encoder_ms", 0.0))
          + float(ai_warm2.get("mask_birefnet_ms", 0.0))
          + float(ai_warm2.get("mask_prompt_ms", 0.0))
          - 50.0,
          json.dumps(ai_warm2)[:240])

    entries_before_live = len(cache_entries(cache_dir))
    rc, live, err = render_mask(frame_a, out_dir / "live.png", out_dir / "live_mask.png", cache_dir,
                                env_extra={"BLAZINGTABLE_FEATURE_CACHE": "0"})
    ai_live = live.get("ai") or {}
    check("live_encode_bypasses_cache",
          rc == 0 and ai_live.get("mask_disk_cache_hit") is False
          and float(ai_live.get("mask_image_encoder_ms", 0.0)) > 0.0
          and float(ai_live.get("mask_birefnet_ms", 0.0)) > 0.0,
          f"rc={rc} {err[-160:]}")
    check("disabled_cache_writes_no_entries",
          len(cache_entries(cache_dir)) == entries_before_live,
          f"before={entries_before_live} after={len(cache_entries(cache_dir))}")

    _, _, ch, live_samples = btio.png_pixels16(out_dir / "live_mask.png")
    _, _, ch_w, warm_samples = btio.png_pixels16(out_dir / "warm_mask.png")
    _, _, ch_c, cold_samples = btio.png_pixels16(out_dir / "cold_mask.png")
    iou_live, diff_live = mask_iou(warm_samples, live_samples)
    check("warm_matte_iou_vs_live_encode",
          ch == 1 and ch_w == 1 and iou_live >= 0.999,
          f"IoU={iou_live:.6f} diff_pixels={diff_live} samples={len(live_samples)}")
    iou_cold, diff_cold = mask_iou(cold_samples, live_samples)
    check("cold_matte_matches_live_encode",
          ch_c == 1 and iou_cold >= 0.999,
          f"IoU={iou_cold:.6f} diff_pixels={diff_cold}")

    leaked = 0
    for p in cache_entries(cache_dir):
        raw = p.read_bytes()
        if str(frame_a).encode() in raw or str(cache_dir).encode() in raw:
            leaked += 1
    check("cache_entries_have_no_absolute_paths", leaked == 0, f"leaked={leaked}")

    largest = max(cache_entries(cache_dir), key=lambda p: p.stat().st_size)
    raw = bytearray(largest.read_bytes())
    raw[len(raw) // 2] ^= 0x5A
    largest.write_bytes(bytes(raw))
    rc, heal, err = render_mask(frame_a, out_dir / "heal.png", out_dir / "heal_mask.png", cache_dir)
    ai_heal = heal.get("ai") or {}
    _, _, ch_h, heal_samples = btio.png_pixels16(out_dir / "heal_mask.png")
    iou_heal, diff_heal = mask_iou(heal_samples, live_samples)
    check("corrupt_real_entry_falls_back_and_heals",
          rc == 0 and float(ai_heal.get("mask_image_encoder_ms", 0.0)) > 0.0
          and ch_h == 1 and iou_heal >= 0.999
          and len(cache_entries(cache_dir)) == entries_before_live
          and cache_entries(cache_dir)[0].exists()
          and sum(p.stat().st_size for p in cache_entries(cache_dir)) > 52 * 1024 * 1024,
          f"rc={rc} enc={ai_heal.get('mask_image_encoder_ms')} IoU={iou_heal:.6f} "
          f"entries={len(cache_entries(cache_dir))} {err[-160:]}")

    rc, miss, err = render_mask(frame_b, out_dir / "frame_b.png", out_dir / "frame_b_mask.png", cache_dir)
    ai_b = miss.get("ai") or {}
    check("second_frame_invalidates_key",
          rc == 0 and ai_b.get("mask_disk_cache_hit") is False
          and float(ai_b.get("mask_image_encoder_ms", 0.0)) > 0.0
          and float(ai_b.get("mask_birefnet_ms", 0.0)) > 0.0
          and len(cache_entries(cache_dir)) > entries_before_live,
          f"rc={rc} hit={ai_b.get('mask_disk_cache_hit')} entries={len(cache_entries(cache_dir))}")

    rc, warm_again, err = render_mask(frame_a, out_dir / "warm_again.png", out_dir / "warm_again_mask.png", cache_dir)
    ai_again = warm_again.get("ai") or {}
    check("first_frame_still_hits_after_second_frame",
          rc == 0 and ai_again.get("mask_disk_cache_hit") is True
          and ai_again.get("mask_birefnet_disk_cache_hit") is True,
          f"rc={rc} {err[-160:]}")

    rc, out, err = run([CLI, "cache", "status", "--json"],
                       env=dict(os.environ, BLAZINGTABLE_BTCACHE_DIR=str(cache_dir)))
    st = json_strict(out, "cache_status_after").get("feature_cache") or {}
    check("cache_status_counts_entries_after_real_run",
          rc == 0 and st.get("entries", 0) >= 5
          and st.get("bytes", 0) > 108 * 1024 * 1024 and str(cache_dir) not in out,
          json.dumps(st)[:200])

    rc, out, err = run([CLI, "cache", "verify", "--json"],
                       env=dict(os.environ, BLAZINGTABLE_BTCACHE_DIR=str(cache_dir)))
    vr = json_strict(out, "cache_verify_real_entries")
    check("cache_verify_real_entries_clean",
          rc == 0 and vr.get("ok") is True and vr.get("corrupt_removed") == 0,
          out[:200])


def test_rpc_precompute(tmp: Path) -> None:
    frame = tmp / "precompute_frame.dng"
    rc, _, err = run([GEN, frame, "512", "384"], timeout=180)
    if rc != 0:
        check("precompute_fixture_generated", False, err[-200:])
        return
    store = str(tmp / "precompute_store")
    warm_cache = tmp / "precompute_warm_cache"
    rc, _, err = render_mask(frame, tmp / "pre_warm.png", tmp / "pre_warm_mask.png", warm_cache)
    env = dict(os.environ, BLAZINGTABLE_BTCACHE_DIR=str(warm_cache))
    proc = subprocess.Popen(
        [CLI, "agent", "--store", store, "--serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env)
    rid = 0

    def rpc(method: str, params=None):
        nonlocal rid
        rid += 1
        req = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            req["params"] = params
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        return json_strict(line, f"rpc_{method.replace('.', '_')}")

    try:
        r = rpc("doc.open", {"doc": "precomp", "path": str(frame)})
        check("precompute_doc_open", "error" not in r, json.dumps(r)[:200])
        r = rpc("ai.cache_precompute",
                {"doc": "precomp", "masks": [{"mode": "subject"}], "width": 1024, "height": 683})
        res = r.get("result") or {}
        check("rpc_ai_cache_precompute_warm_hit",
              "error" not in r and res.get("mask_disk_cache_hit") is True
              and res.get("mask_birefnet_disk_cache_hit") is True
              and float(res.get("mask_image_encoder_ms", 1.0)) == 0.0
              and (res.get("feature_cache") or {}).get("entries", 0) >= 3,
              json.dumps(r)[:300])
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
    check("precompute_session_clean_exit", proc.returncode == 0, f"rc={proc.returncode}")


def test_exif_orientation_with_feature_cache(tmp: Path) -> None:
    """EXIF 1/3/6/8 upright alignment with .btcache/ left ON (default-ON cache path)."""
    import math
    import struct
    from test_p16_wave2_oracles import write_tiff_rgb16

    cache_dir = tmp / "exif_cache"
    out_dir = tmp / "exif_out"
    out_dir.mkdir(parents=True, exist_ok=True)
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

    def render_orient(src: Path, out: Path, mask: Path):
        env = dict(os.environ, BLAZINGTABLE_BTCACHE_DIR=str(cache_dir))
        env.pop("BLAZINGTABLE_FEATURE_CACHE", None)  # default-ON cache path under test
        rc, stdout, err = run([CLI, "render", str(src), str(out), "--width", str(uw),
                               "--out-ext", "png", "--bpp", "8", "--ai-mask", "subject",
                               "--ai-mask-out", str(mask), "--overwrite", "--log-json"],
                              timeout=900, env=env)
        return rc, json_strict(stdout, f"render_orient_{uw}x{uh}"), err

    masks = {}
    for orient in (1, 3, 6, 8):
        sw, sh = (uw, uh) if orient in (1, 3) else (uh, uw)

        def scene(sx, sy, orient=orient):
            if orient == 1:
                x, y = sx, sy
            elif orient == 3:
                x, y = uw - 1 - sx, uh - 1 - sy
            elif orient == 6:
                x, y = uw - 1 - sy, sx
            else:
                x, y = sy, uh - 1 - sx
            return upright[y * uw + x]

        src = write_tiff_rgb16(tmp / f"exif_cache_{orient}.tif", sw, sh, scene, orient)
        out = out_dir / f"exif_cache_{orient}.png"
        mask = out_dir / f"exif_cache_mask_{orient}.png"
        rc, doc, err = render_orient(src, out, mask)
        ok = rc == 0 and out.is_file() and mask.is_file()
        check(f"exif_cache_{orient}_renders", ok, f"rc={rc} {err[-200:]}")
        if not ok:
            continue
        ow, oh = struct.unpack(">II", out.read_bytes()[16:24])
        mw, mh, ch, pixels = btio.png_pixels16(mask)
        check(f"exif_cache_{orient}_dimensions", (ow, oh) == (uw, uh) and (mw, mh) == (uw, uh),
              f"rgb={ow}x{oh} mask={mw}x{mh}")
        if (mw, mh) != (uw, uh):
            continue
        fg = {i for i in range(mw * mh) if pixels[i * ch] > 32767}
        frac = len(fg) / (mw * mh)
        cx = sum(i % mw for i in fg) / len(fg) / (mw - 1) if fg else 0.0
        cy = sum(i // mw for i in fg) / len(fg) / (mh - 1) if fg else 0.0
        masks[orient] = (fg, cx, cy)
        iou = len(fg & masks[1][0]) / len(fg | masks[1][0]) if 1 in masks and fg | masks[1][0] else 0.0
        detail = (f"fg_frac={frac:.6f} centroid=({cx:.6f},{cy:.6f}) IoU={iou:.6f} "
                  f"cache_hit={(doc.get('ai') or {}).get('mask_disk_cache_hit')}")
        check(f"exif_cache_{orient}_localized",
              0.01 <= frac <= 0.50 and 0.08 <= cx <= 0.48 and 0.08 <= cy <= 0.52, detail)
        if orient != 1:
            base = masks.get(1)
            check(f"exif_cache_{orient}_alignment_with_cache_on",
                  base is not None and iou >= 0.85
                  and abs(cx - base[1]) < 0.04 and abs(cy - base[2]) < 0.04, detail)

        out2 = out_dir / f"exif_cache_{orient}_warm.png"
        mask2 = out_dir / f"exif_cache_mask_{orient}_warm.png"
        rc2, doc2, err2 = render_orient(src, out2, mask2)
        ai2 = doc2.get("ai") or {}
        check(f"exif_cache_{orient}_warm_hits_disk_cache",
              rc2 == 0 and doc2.get("ok") is True
              and ai2.get("mask_disk_cache_hit") is True
              and ai2.get("mask_birefnet_disk_cache_hit") is True
              and float(ai2.get("mask_image_encoder_ms", 1.0)) == 0.0
              and float(ai2.get("mask_birefnet_ms", 1.0)) == 0.0,
              f"rc={rc2} hit={ai2.get('mask_disk_cache_hit')} "
              f"biref_hit={ai2.get('mask_birefnet_disk_cache_hit')} "
              f"enc={ai2.get('mask_image_encoder_ms')} biref={ai2.get('mask_birefnet_ms')} {err2[-160:]}")
        if mask2.is_file():
            _, _, ch2, pixels2 = btio.png_pixels16(mask2)
            iou2, diff2 = mask_iou(pixels, pixels2)
            check(f"exif_cache_{orient}_warm_matte_identical",
                  ch2 == ch and iou2 >= 0.999 and diff2 == 0,
                  f"IoU={iou2:.6f} diff_pixels={diff2}")
    check("exif_cache_entries_written", len(cache_entries(cache_dir)) >= 3,
          f"entries={len(cache_entries(cache_dir))}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bt_p19_track_a_") as td:
        tmp = Path(td)
        test_store_contract(tmp)
        test_describe_and_rpc_surface(tmp)
        if sam_weights_installed():
            test_real_feature_cache(tmp)
            test_rpc_precompute(tmp)
            test_exif_orientation_with_feature_cache(tmp)
        else:
            print("[SKIP] sam31/birefnet_v2 weights not installed: real cache latency/IoU proofs skipped",
                  flush=True)
    print(f"P19_TRACK_A_FPN_CACHE pass={PASS} fail={FAIL}", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
