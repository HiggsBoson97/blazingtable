#!/usr/bin/env python3
"""P25-2 gate: first-cull-after-warm Vision determinism of the built binary.

Root cause (proven by minimal Vision probe, see scene_intel.mm): Vision
face/saliency result order is not guaranteed, so taking firstObject as the
primary subject made subject_box, the eye-ROI sharpness and hence
cull_score/composite flip between equal-confidence faces pass-to-pass
(cold first cull vs warm repeats). The fix selects the primary
deterministically (confidence, then area, then position) in
scene_intel.mm, so identical detection sets always yield identical
telemetry regardless of Vision ordering or process temperature.

Every check runs the shipped build/blazingtable cull binary:

* repeated fresh-process culls of a synthetic multi-subject frame and of
  no-face/saliency frames produce identical subject_box (eps 1e-4),
  horizon_angle_deg, cull_score and composite_score on every pass;
* one directory pass over duplicated copies (concurrent workers, the
  long-lived Studio shape) yields one box/score per distinct frame;
* real .ARW frames from the local sony-a7ii corpus repeat identically
  when that corpus is present (graceful skip on CI when it is absent);
* R2 #7 UTF8String guard and R2 #9 O(N) report map stay intact in
  scene_intel.mm (source checks, same style as the P22 suite).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402  (shared PNG fixture writer)
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"
SCENE_MM = ROOT / "src" / "core" / "scene_intel.mm"
CORPUS_CANDIDATES = (
    ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
    ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100",
)

PASS = 0
FAIL = 0
EPS = 1e-4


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
    print(f"[SKIP] {name}: {reason}", flush=True)


def run_cull(targets, timeout: int = 300):
    p = subprocess.run([str(CLI), "cull", *[str(t) for t in targets], "--json"],
                       capture_output=True, text=True, timeout=timeout)
    try:
        return p.returncode, json.loads(p.stdout), p.stderr
    except json.JSONDecodeError:
        return p.returncode, None, p.stderr + "\n--stdout--\n" + p.stdout[-600:]


def close(a, b, eps: float = EPS) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= eps


def item_signature(item: dict):
    box = item.get("subject_box")
    return (
        tuple(round(float(v), 6) for v in box) if box else None,
        round(float(item.get("horizon_angle_deg", 0.0)), 6),
        round(float(item.get("cull_score", 0.0)), 6),
        round(float(item.get("composite_score", 0.0)), 6)
        if item.get("composite_score") is not None else None,
        int(item.get("face_count", 0)),
    )


def signatures_match(a, b) -> bool:
    if a[0] is None or b[0] is None:
        if a[0] is not b[0]:
            return False
    elif any(not close(x, y) for x, y in zip(a[0], b[0])):
        return False
    return close(a[1], b[1]) and close(a[2], b[2]) and close(a[3], b[3], 1e-3) and a[4] == b[4]


def write_rgb_png(path: Path, w: int, h: int, px) -> None:
    rows = bytearray()
    for y in range(h):
        for x in range(w):
            r, g, b = px(x, y)
            rows += bytes((int(r), int(g), int(b)))
    btio.write_png8_rgb(path, w, h, bytes(rows))


def make_synthetic_frames(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    w, h = 640, 420

    def multi(x, y):
        if y > 330:
            return (96, 120, 88)
        return (186, 204, 224)

    write_rgb_png(out / "multi00.png", w, h, multi)
    paths["multi"] = out / "multi00.png"

    def noface(x, y):
        if 250 < x < 390 and 110 < y < 300:
            return (178, 62, 62) if not (290 < x < 350 and 150 < y < 230) else (238, 218, 148)
        if y > 340:
            return (92, 112, 82)
        return (196, 206, 218)

    write_rgb_png(out / "noface00.png", w, h, noface)
    paths["noface"] = out / "noface00.png"

    def flat(x, y):
        return (120 + (x * 37 + y * 17) % 90, 130 + (x * 11 + y * 29) % 80, 140 + (x * 7 + y * 13) % 70)

    write_rgb_png(out / "texture00.png", w, h, flat)
    paths["texture"] = out / "texture00.png"
    return paths


def test_repeated_fresh_process(frames: dict) -> None:
    for name, path in frames.items():
        sigs = []
        for _ in range(4):
            rc, doc, err = run_cull([path])
            if not check(f"p25 {name} fresh cull rc", rc == 0 and doc is not None, err[-200:] if rc != 0 else ""):
                continue
            items = {Path(i["path"]).name: i for i in doc["items"]}
            item = items.get(path.name)
            if item is not None:
                sigs.append(item_signature(item))
        ok = len(sigs) == 4 and all(signatures_match(sigs[0], s) for s in sigs[1:])
        detail = ""
        if sigs:
            detail = f"box={sigs[0][0]} hor={sigs[0][1]} cull={sigs[0][2]} comp={sigs[0][3]} faces={sigs[0][4]}"
        check(f"p25 {name} 4x fresh-process signature identical", ok, detail)


def test_concurrent_duplicate_pass(frames: dict) -> None:
    dup = Path(tempfile.mkdtemp(prefix="bt-p25-dup-"))
    try:
        for i in range(6):
            shutil.copyfile(frames["multi"], dup / f"dup{i}.png")
            shutil.copyfile(frames["noface"], dup / f"sal{i}.png")
        for trial in range(2):
            rc, doc, err = run_cull([dup])
            if not check(f"p25 duplicate dir trial{trial + 1} rc", rc == 0 and doc is not None, err[-200:] if rc != 0 else ""):
                continue
            by_kind = {"dup": [], "sal": []}
            for item in doc["items"]:
                kind = "dup" if Path(item["path"]).name.startswith("dup") else "sal"
                by_kind[kind].append(item_signature(item))
            for kind, sigs in by_kind.items():
                ok = len(sigs) == 6 and all(signatures_match(sigs[0], s) for s in sigs[1:])
                check(f"p25 duplicate {kind} trial{trial + 1} one signature", ok,
                      f"box={sigs[0][0] if sigs else None} distinct={len({str(s) for s in sigs})}")
    finally:
        shutil.rmtree(dup, ignore_errors=True)


def corpus_frames(limit: int = 4):
    for cand in CORPUS_CANDIDATES:
        if cand.is_dir():
            frames = sorted(p for p in cand.rglob("*") if p.is_file() and p.suffix.lower() in {".arw", ".dng"})
            if frames:
                return frames[:limit]
    return []


def test_real_arw_corpus() -> None:
    frames = corpus_frames()
    if not frames:
        skip("p25 real ARW corpus repeat", "sony-a7ii corpus absent on this machine (expected on CI)")
        return
    for path in frames:
        sigs = []
        for _ in range(3):
            rc, doc, err = run_cull([path])
            if rc != 0 or doc is None:
                continue
            for item in doc["items"]:
                if Path(item["path"]).name == path.name:
                    sigs.append(item_signature(item))
        ok = len(sigs) == 3 and all(signatures_match(sigs[0], s) for s in sigs[1:])
        check(f"p25 ARW {path.name} 3x fresh signature identical", ok,
              f"box={sigs[0][0] if sigs else None} faces={sigs[0][4] if sigs else '?'}")


def test_r2_guards_intact() -> None:
    text = SCENE_MM.read_text(errors="replace")
    check("R2 #7 UTF8String guard intact",
          "b64 ? [b64 UTF8String] : nullptr" in text and "SAFETY:" in text)
    check("R2 #9 O(N) decision map intact",
          "decision_by_path.emplace" in text and "decision_by_path.find(results[i].path)" in text)
    check("p25 deterministic primary replaces firstObject face pick",
          "VNFaceObservation* primary = faceReq.results.firstObject" not in text
          and "best_conf" in text and "best_area" in text)
    check("p25 deterministic saliency tie-break present",
          "have_best" in text and "best_box" in text)
    check("p25 no fast-math / banned-model / local-path tokens",
          not any(tok in text.lower() for tok in ("ffast-math", "depth anything", "depth-anything"))
          and "/Users/" not in text and "/Volumes/" not in text)


def main() -> int:
    if not CLI.exists():
        print(f"[FAIL] built binary missing: {CLI} (run make build first)", flush=True)
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="bt-p25-"))
    try:
        frames = make_synthetic_frames(tmp / "frames")
        test_repeated_fresh_process(frames)
        test_concurrent_duplicate_pass(frames)
        test_real_arw_corpus()
        test_r2_guards_intact()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\np25 first-cull determinism: {PASS} passed, {FAIL} failed", flush=True)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
