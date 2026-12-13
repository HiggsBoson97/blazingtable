#!/usr/bin/env python3
"""Phase 1b field-test regressions (B6/B7/B8/B10/B11/B12).

Covers the six fixes that came out of the 2026-12 field test:
  B6  continuous, non-saturating focus/cull scoring
  B7  burst ids, per-item CPU/wall timing, batch CPU total
  B8  per-eye telemetry and suspect-vs-reject closed-eye policy
  B10 capture DateTimeOriginal / sparse-DNG ISO+model / EXIF round-trip
  B11 real ICC profile bytes in exported JPEG/PNG/TIFF (measured, not guessed)
  B12 doc.close release telemetry

Run: python3 tests/test_p5_track1b.py
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "build"
CLI = B / "blazingtable"
GEN = B / "gen_torture_dng"
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402  (single-binary CLI funnel)
CORPUS_CANDIDATES = (
    ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
    ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100",
)
CORPUS = next((p for p in CORPUS_CANDIDATES if p.is_dir()), CORPUS_CANDIDATES[0])
ACTOR = {"kind": "agent", "id": "p5-track1b", "model": "regression"}

fail = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fail.append((name, detail))


def run(cmd, timeout=300, stdin=None):
    return subprocess.run(btio.cli_argv(cmd), capture_output=True, text=True,
                          timeout=timeout, input=stdin)


def studio_rpc(store, reqs, timeout=600):
    body = "\n".join(json.dumps(r) for r in reqs)
    r = run([CLI, "agent", "--store", store, "--rpc-file", "-"], timeout=timeout, stdin=body)
    out = []
    for line in (r.stdout or "").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"raw": line})
    return out, r.stderr


def res(resp):
    return resp.get("result", {}) if isinstance(resp, dict) else {}


def write_png(path: Path, w: int, h: int, pixel):
    """Tiny 8-bit RGB PNG writer (only stdlib) so the test has no deps."""
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # filter: none
        for x in range(w):
            rows.extend(pixel(x, y))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(rows), 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def open_commit_render(store, raw, out_path, fmt, **output):
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
         "params": {"doc": "d", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "d", "expect_head": "*", "actor": ACTOR,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.05}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "render",
         "params": {"doc": "d", "out_path": str(out_path),
                    "output": {"format": fmt, **output}}},
    ]
    resp, err = studio_rpc(store, reqs)
    return resp, err


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="p5_track1b_"))
    store = tmp / "store"
    store.mkdir()

    probe = tmp / "probe.dng"
    r = run([GEN, probe, 320, 240])
    if r.returncode != 0 or not probe.exists():
        print("FATAL: could not generate synthetic DNG:", r.stderr)
        return 1

    # ---------------------------------------------------------------- B6 + B7
    # Sharp checkerboard vs flat grey: raw RMS-Laplacian must separate them and
    # the smooth map must stay strictly below the 100 ceiling.
    cull_dir = tmp / "cull"
    cull_dir.mkdir()
    sharp = cull_dir / "sharp.png"
    flat = cull_dir / "flat.png"
    write_png(sharp, 160, 120,
              lambda x, y: ((255, 255, 255) if ((x // 8) + (y // 8)) % 2 else (0, 0, 0)))
    write_png(flat, 160, 120, lambda x, y: (128, 128, 128))
    t0 = 1_700_000_000.0
    os.utime(sharp, (t0, t0))
    os.utime(flat, (t0 + 1.0, t0 + 1.0))

    # Burst fixture: pairs 1.5 s apart, 10 s between pairs.
    burst_dir = tmp / "burst"
    burst_dir.mkdir()
    burst_times = {"b1.png": t0, "b2.png": t0 + 1.5,
                   "b3.png": t0 + 10.0, "b4.png": t0 + 11.5}
    for name, ts in burst_times.items():
        p = burst_dir / name
        write_png(p, 64, 48, lambda x, y: (90, 120, 150))
        os.utime(p, (ts, ts))

    resp, err = studio_rpc(store, [
        {"jsonrpc": "2.0", "id": 1, "method": "shoot.cull",
         "params": {"path": str(cull_dir)}},
        {"jsonrpc": "2.0", "id": 2, "method": "shoot.cull",
         "params": {"path": str(burst_dir)}},
    ])
    by_id = {x.get("id"): res(x) for x in resp}

    cull = by_id.get(1, {})
    items = {Path(it["path"]).name: it for it in cull.get("items", [])}
    check("B6a_sharpness_fields_present",
          all(k in it for it in items.values()
              for k in ("raw_sharpness", "focus_sharpness", "cull_score")),
          sorted(items))
    if "sharp.png" in items and "flat.png" in items:
        s, f = items["sharp.png"], items["flat.png"]
        check("B6b_raw_sharpness_separates_sharp_from_flat",
              s["raw_sharpness"] > 2.0 * max(f["raw_sharpness"], 1e-6),
              f"{s['raw_sharpness']:.4f} vs {f['raw_sharpness']:.4f}")
        check("B6c_focus_map_is_monotonic",
              s["focus_sharpness"] > f["focus_sharpness"],
              f"{s['focus_sharpness']:.2f} vs {f['focus_sharpness']:.2f}")
        check("B6d_no_saturation_at_100",
              all(it["focus_sharpness"] < 99.999 for it in items.values()),
              [round(it["focus_sharpness"], 3) for it in items.values()])
        check("B6e_flat_frame_is_not_a_pick",
              f["pick_flag"] != "pick" and s["cull_score"] > f["cull_score"],
              f"{s['pick_flag']}/{s['cull_score']:.1f} vs "
              f"{f['pick_flag']}/{f['cull_score']:.1f}")
    else:
        check("B6b_raw_sharpness_separates_sharp_from_flat", False, "items missing")

    check("B6f_eyes_telemetry_invariants",
          all(0 <= it["eyes_detected_count"] <= 2 and
              0 <= it["eyes_closed_count"] <= it["eyes_detected_count"] and
              0.0 <= it["eye_closed_confidence"] <= 1.0 and
              0.0 <= it["min_eye_aspect_ratio"] <= 1.0 and
              not (it["pick_flag"] == "pick" and it["suspect_reasons"])
              for it in items.values()),
          err.strip()[-200:])

    burst = by_id.get(2, {})
    bitems = {Path(it["path"]).name: it for it in burst.get("items", [])}
    check("B7a_burst_ids_present",
          all(str(it.get("burst_id", "")).startswith("burst_")
              for it in bitems.values()), sorted(bitems))
    if len(bitems) == 4:
        check("B7b_burst_grouping_by_capture_time",
              bitems["b1.png"]["burst_id"] == bitems["b2.png"]["burst_id"] and
              bitems["b3.png"]["burst_id"] == bitems["b4.png"]["burst_id"] and
              bitems["b1.png"]["burst_id"] != bitems["b3.png"]["burst_id"],
              {k: v["burst_id"] for k, v in sorted(bitems.items())})
    else:
        check("B7b_burst_grouping_by_capture_time", False, sorted(bitems))
    check("B7c_per_item_cpu_and_wall_timing",
          all(it.get("cpu_ms", 0) > 0 and it.get("wall_ms", 0) > 0 and
              it.get("ms", 0) > 0 for it in bitems.values()),
          [(it["cpu_ms"], it["wall_ms"]) for it in bitems.values()])
    check("B7d_batch_cpu_total_and_mean",
          burst.get("cpu_ms_total", 0) > 0 and
          abs(burst.get("ms_per_image", 0) -
              sum(it["ms"] for it in bitems.values()) / max(len(bitems), 1)) < 0.01,
          f"cpu_total={burst.get('cpu_ms_total')} ms_per_image={burst.get('ms_per_image')}")

    # B8 hard-vs-suspect policy holds for a real corpus directory too.
    if CORPUS.is_dir():
        raws = sorted(p for p in CORPUS.iterdir()
                      if p.suffix.lower() in (".dng", ".arw"))
        if raws:
            tdir = tmp / "eyes"
            tdir.mkdir()
            for i, src in enumerate(raws):
                dst = tdir / f"{i:03d}{src.suffix.lower()}"
                try:
                    dst.symlink_to(src)
                except OSError:
                    pass
            resp, _ = studio_rpc(store, [
                {"jsonrpc": "2.0", "id": 1, "method": "shoot.cull",
                 "params": {"path": str(tdir)}},
            ])
            citems = res(resp[0]).get("items", []) if resp else []
            bad = [it for it in citems
                   if "closed_eyes" in it.get("reject_reasons", []) and
                   ("closed_eyes_suspect" in it.get("suspect_reasons", []) or
                    it.get("face_count", 0) != 1)]
            check("B8a_closed_eyes_hard_reject_only_single_face", not bad,
                  f"{len(citems)} items, {len(bad)} conflicting")
            check("B8b_suspect_is_review_never_reject",
                  all(it.get("pick_flag") == "review"
                      for it in citems if "closed_eyes_suspect" in it.get("suspect_reasons", [])),
                  f"{sum(1 for it in citems if 'closed_eyes_suspect' in it.get('suspect_reasons', []))}"
                  f" suspects / {sum(1 for it in citems if it.get('eyes_detected_count', 0) > 0)}"
                  " frames with eyes")
        else:
            check("B8a_closed_eyes_hard_reject_only_single_face", True, "no RAW in corpus")
            check("B8b_suspect_is_review_never_reject", True, "no RAW in corpus")
    else:
        check("B8a_closed_eyes_hard_reject_only_single_face", True, "corpus absent")
        check("B8b_suspect_is_review_never_reject", True, "corpus absent")

    # ---------------------------------------------------------------- B10/B11
    # Prefer a real sparse mobile DNG (OnePlus) when the corpus is available.
    oneplus = None
    if CORPUS.is_dir():
        oneplus = next(iter(sorted(CORPUS.glob("IMG*.dng"))), None)
    raw = oneplus or probe
    renders = {}
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
         "params": {"doc": "d", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "d", "expect_head": "*", "actor": ACTOR,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.05}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "doc.inspect", "params": {"doc": "d"}},
        {"jsonrpc": "2.0", "id": 4, "method": "render",
         "params": {"doc": "d", "out_path": str(tmp / "meta.tif"),
                    "output": {"format": "tiff", "bit_depth": 16}}},
        {"jsonrpc": "2.0", "id": 5, "method": "render",
         "params": {"doc": "d", "out_path": str(tmp / "srgb.jpg"),
                    "output": {"format": "jpeg", "quality": 88}}},
        {"jsonrpc": "2.0", "id": 6, "method": "render",
         "params": {"doc": "d", "out_path": str(tmp / "srgb8.tif"),
                    "output": {"format": "tiff", "bit_depth": 8}}},
        {"jsonrpc": "2.0", "id": 7, "method": "render",
         "params": {"doc": "d", "out_path": str(tmp / "srgb8.png"),
                    "output": {"format": "png", "bit_depth": 8}}},
        {"jsonrpc": "2.0", "id": 8, "method": "render",
         "params": {"doc": "d", "out_path": str(tmp / "p3.jpg"),
                    "output": {"format": "jpeg", "color_space": "display-p3",
                               "quality": 88}}},
        {"jsonrpc": "2.0", "id": 9, "method": "doc.close", "params": {"doc": "d"}},
    ]
    resp, err = studio_rpc(store, reqs, timeout=900)
    by_id = {x.get("id"): x for x in resp}
    inspect = res(by_id.get(3, {}))
    exif = inspect.get("exif", {})
    check("B10a_capture_datetime_exposed",
          "capture_datetime" in exif and "date_time_original" in exif and
          exif["capture_datetime"] == exif["date_time_original"],
          {k: exif.get(k) for k in ("capture_datetime", "date_time_original")})
    if oneplus is not None:
        check("B10b_sparse_mobile_dng_identity",
              exif.get("model") == "OnePlus 12" and
              str(exif.get("model", "")).strip().isdigit() is False and
              exif.get("iso", 0) >= 100,
              {k: exif.get(k) for k in ("make", "model", "iso")})
        check("B10c_capture_datetime_is_real_exif",
              str(exif.get("capture_datetime", "")).startswith("2026:"),
              exif.get("capture_datetime"))
    else:
        check("B10b_sparse_mobile_dng_identity", True, "corpus absent")
        check("B10c_capture_datetime_is_real_exif", True, "corpus absent")

    for rid in (4, 5, 6, 7, 8):
        renders[rid] = res(by_id.get(rid, {}))
    check("B11a_icc_flag_is_measured",
          all("icc" in r and isinstance(r["icc"].get("embedded"), bool)
              for r in renders.values()),
          {k: v.get("icc") for k, v in renders.items()})

    def has_icc(path: Path) -> bool:
        b = path.read_bytes()
        low = b.decode("latin1")
        return ("ICC_PROFILE" in low or b"iCCP" in b or b"acsp" in b or
                (b"colr" in b and b"prof" in b))

    for rid, name, want in ((5, "srgb.jpg", True), (6, "srgb8.tif", True),
                            (7, "srgb8.png", True), (8, "p3.jpg", True)):
        p = tmp / name
        actual = has_icc(p) if p.exists() else False
        reported = renders[rid].get("icc", {}).get("embedded")
        check(f"B11b_{name}_real_icc_bytes",
              p.exists() and actual == want and reported == actual,
              f"bytes={actual} reported={reported}")

    # The sRGB TIFF must also carry the capture timestamp/identity.
    tif = tmp / "meta.tif"
    if tif.exists():
        blob = tif.read_bytes()
        dt = str(exif.get("capture_datetime", ""))
        check("B10d_tiff_embeds_datetime_original",
              (not dt) or dt.encode("ascii") in blob,
              dt)
        if oneplus is not None:
            check("B10e_tiff_embeds_real_model", b"OnePlus 12" in blob, "")
            cli_out = tmp / "cli.jpg"
            r = run([CLI, raw, cli_out], timeout=300)
            cblob = cli_out.read_bytes() if cli_out.exists() else b""
            check("B10f_cli_export_embeds_exif_and_icc",
                  r.returncode == 0 and cli_out.exists() and
                  dt.encode("ascii") in cblob and b"ICC_PROFILE" in cblob,
                  r.stderr.strip()[-160:])

    # ---------------------------------------------------------------- B12
    store2 = tmp / "store_close"
    r1 = run([CLI, "agent", "--store", store2, "--rpc-file", "-"], stdin="\n".join(json.dumps(x) for x in [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
         "params": {"doc": "a", "path": str(probe)}},
        {"jsonrpc": "2.0", "id": 2, "method": "doc.open",
         "params": {"doc": "b", "path": str(probe)}},
        {"jsonrpc": "2.0", "id": 3, "method": "doc.close", "params": {"doc": "a"}},
        {"jsonrpc": "2.0", "id": 4, "method": "doc.close", "params": {"doc": "b"}},
    ]))
    cby = {}
    for line in (r1.stdout or "").splitlines():
        if line.strip():
            o = json.loads(line)
            cby[o.get("id")] = res(o)
    c1, c2 = cby.get(3, {}), cby.get(4, {})
    check("B12a_close_telemetry_shape",
          all(k in c1 for k in ("doc", "closed", "released_source", "cached_sources",
                                "cache_bytes", "metal_allocated_bytes")),
          sorted(c1))
    check("B12b_close_releases_last_reference",
          c1.get("released_source") is False and c1.get("cached_sources") == 1 and
          c2.get("released_source") is True and c2.get("cached_sources") == 0,
          f"first={c1} second={c2}")

    print()
    if fail:
        print(f"FAILED: {len(fail)} check(s)")
        for name, detail in fail:
            print(" -", name, detail)
        return 1
    print("ALL P5 TRACK 1B REGRESSION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
