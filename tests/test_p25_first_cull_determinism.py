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



def _ellipse(buf, w, h, cx, cy, rx, ry, col):
    x0, x1 = max(0, int(cx - rx)), min(w, int(cx + rx) + 1)
    y0, y1 = max(0, int(cy - ry)), min(h, int(cy + ry) + 1)
    if rx <= 0 or ry <= 0:
        return
    for y in range(y0, y1):
        dy = (y - cy) / ry
        row = y * w
        for x in range(x0, x1):
            dx = (x - cx) / rx
            if dx * dx + dy * dy <= 1.0:
                i = (row + x) * 3
                buf[i], buf[i + 1], buf[i + 2] = col


def _rect(buf, w, h, x0, y0, x1, y1, col):
    for y in range(max(0, int(y0)), min(h, int(y1))):
        for x in range(max(0, int(x0)), min(w, int(x1))):
            i = (y * w + x) * 3
            buf[i], buf[i + 1], buf[i + 2] = col


def _line(buf, w, h, x0, y0, x1, y1, col, thick):
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    for k in range(n + 1):
        t = k / max(1, n)
        _ellipse(buf, w, h, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, thick, thick, col)


def _soft_face(buf, w, h, cx, cy, rx):
    ry = rx * 1.18
    _rect(buf, w, h, cx - rx * 0.18, cy + ry * 0.55, cx + rx * 0.18, cy + ry * 1.05, (205, 165, 135))
    _ellipse(buf, w, h, cx, cy + ry * 1.25, rx * 1.5, ry * 0.55, (90, 95, 120))
    for ti in range(12, 0, -1):
        t = ti / 12
        f = 1 - 0.35 * t
        _ellipse(buf, w, h, cx, cy, rx * f, ry * f, (int(225 - 18 * t), int(185 - 12 * t), int(155 - 10 * t)))
    _ellipse(buf, w, h, cx, cy - ry * 0.52, rx * 1.03, ry * 0.62, (62, 48, 38))
    _ellipse(buf, w, h, cx, cy + ry * 0.08, rx * 0.94, ry * 0.80, (214, 175, 148))
    for s in (-1, 1):
        _ellipse(buf, w, h, cx + s * rx * 1.05, cy + ry * 0.05, rx * 0.16, ry * 0.22, (210, 170, 140))
        _line(buf, w, h, cx + s * rx * 0.12, cy - ry * 0.20, cx + s * rx * 0.52, cy - ry * 0.25, (70, 52, 40), rx * 0.045)
        ex, ey, ew, eh = cx + s * rx * 0.32, cy - ry * 0.02, rx * 0.30, ry * 0.13
        _ellipse(buf, w, h, ex, ey, ew, eh, (245, 242, 238))
        _ellipse(buf, w, h, ex, ey, ew * 0.55, eh * 0.75, (95, 70, 50))
        _ellipse(buf, w, h, ex, ey + eh * 0.1, ew * 0.28, eh * 0.45, (35, 25, 20))
        _ellipse(buf, w, h, ex - ew * 0.15, ey - eh * 0.3, ew * 0.14, eh * 0.2, (255, 255, 255))
        _line(buf, w, h, ex - ew * 0.8, ey - eh * 0.85, ex + ew * 0.8, ey - eh * 0.95, (90, 65, 50), rx * 0.03)
        _ellipse(buf, w, h, cx + s * rx * 0.45, cy + ry * 0.25, rx * 0.14, ry * 0.07, (215, 165, 140))
        _ellipse(buf, w, h, cx + s * rx * 0.10, cy + ry * 0.34, rx * 0.05, ry * 0.03, (165, 120, 95))
    _line(buf, w, h, cx, cy + ry * 0.10, cx - rx * 0.04, cy + ry * 0.30, (190, 145, 115), rx * 0.03)
    my = cy + ry * 0.55
    _line(buf, w, h, cx - rx * 0.28, my, cx + rx * 0.28, my, (140, 75, 75), rx * 0.035)
    _ellipse(buf, w, h, cx, my + ry * 0.05, rx * 0.24, ry * 0.05, (165, 90, 90))


def _blur3(src, w, h, horizontal):
    out = bytearray(len(src))
    for y in range(h):
        for x in range(w):
            r = g = b = 0
            for d in (-1, 0, 1):
                xx = min(w - 1, max(0, x + d)) if horizontal else x
                yy = y if horizontal else min(h - 1, max(0, y + d))
                i = (yy * w + xx) * 3
                r += src[i]
                g += src[i + 1]
                b += src[i + 2]
            o = (y * w + x) * 3
            out[o], out[o + 1], out[o + 2] = r // 3, g // 3, b // 3
    return out


def write_two_face_png(path: Path) -> None:
    w, h, s = 1024, 512, 2
    buf = bytearray(w * s * h * s * 3)
    for y in range(h * s):
        base = (175, 195, 215) if y < h * s * 0.78 else (95, 115, 85)
        for x in range(w * s):
            i = (y * w * s + x) * 3
            buf[i], buf[i + 1], buf[i + 2] = base
    _soft_face(buf, w * s, h * s, w * s * 0.27, h * s * 0.46, w * s * 0.115)
    _soft_face(buf, w * s, h * s, w * s * 0.72, h * s * 0.44, w * s * 0.095)
    img = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            o = (y * w + x) * 3
            for dy in (0, 1):
                for dx in (0, 1):
                    i = ((2 * y + dy) * w * s + 2 * x + dx) * 3
                    img[o] += buf[i] // 4
                    img[o + 1] += buf[i + 1] // 4
                    img[o + 2] += buf[i + 2] // 4
    img = _blur3(_blur3(img, w, h, True), w, h, False)
    btio.write_png8_rgb(path, w, h, bytes(img))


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
    write_two_face_png(out / "twoface00.png")
    paths["twoface"] = out / "twoface00.png"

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
        passes = 10 if name == "twoface" else 4
        sigs = []
        for _ in range(passes):
            rc, doc, err = run_cull([path])
            if not check(f"p25 {name} fresh cull rc", rc == 0 and doc is not None, err[-200:] if rc != 0 else ""):
                continue
            items = {Path(i["path"]).name: i for i in doc["items"]}
            item = items.get(path.name)
            if item is not None:
                sigs.append(item_signature(item))
        if name == "twoface":
            check("p25 twoface frame actually exercises multi-face detection",
                  bool(sigs) and sigs[0][4] >= 2,
                  f"face_count={sigs[0][4] if sigs else '?'}")
        ok = len(sigs) == passes and all(signatures_match(sigs[0], s) for s in sigs[1:])
        detail = ""
        if sigs:
            detail = f"box={sigs[0][0]} hor={sigs[0][1]} cull={sigs[0][2]} comp={sigs[0][3]} faces={sigs[0][4]}"
        check(f"p25 {name} {passes}x fresh-process signature identical", ok, detail)


def test_concurrent_duplicate_pass(frames: dict) -> None:
    dup = Path(tempfile.mkdtemp(prefix="bt-p25-dup-"))
    try:
        for i in range(6):
            shutil.copyfile(frames["twoface"], dup / f"dup{i}.png")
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
    local_roots = (chr(47) + "Use" + "rs" + chr(47), chr(47) + "Volu" + "mes" + chr(47))
    check("p25 no fast-math / banned-model / local-path tokens",
          not any(tok in text.lower() for tok in ("ffast-math", "depth anything", "depth-anything"))
          and not any(root in text for root in local_roots))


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
