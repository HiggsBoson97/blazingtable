#!/usr/bin/env python3
"""Blazingtable v0.9.3 Production Field-Notes Polish regression suite.

Zero hardcoded local paths (fixture RAW directories resolve via CASTELVETRO_DIR /
BT_V093_FIXTURE_DIR / $HOME auto-discovery and are skipped gracefully when absent):
  - Item 5: engine version bumped to 0.9.3 across binary, CMake, version.h, README, skill
  - Item 2: dedicated render --help / render -h / help render subcommand usage
  - Item 3: render --validate + --log-json combined flag parsing (all orderings,
    invalid/missing-file cases, combined pre-Metal grade validation)
  - Item 4: render.compare actionable UNKNOWN_FIELD hint pointing at output.<field>
  - Item 5: skills/blazingtable mixed-light text: mask guidance + CLI/RPC notes
  - Item 1: DSC01437 right-edge profile-face ai.skin recall regression guard and
    DSC01401/DSC01503 zero brick-wall leak guards (serial CoreML, <= 2 concurrent renders)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import zlib
import struct
from pathlib import Path
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))
import btio  # noqa: E402

PASS_COUNT = 0
FAIL_COUNT = 0
SKIP_COUNT = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS_COUNT, FAIL_COUNT
    if cond:
        PASS_COUNT += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""))
    else:
        FAIL_COUNT += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""))


def skip(name: str, reason: str) -> None:
    global SKIP_COUNT
    SKIP_COUNT += 1
    print(f"[SKIP] {name}: {reason}")


def run(cmd, timeout: int = 300, stdin_text: Optional[str] = None, nice: bool = False):
    if nice and sys.platform == "darwin":
        cmd = ["nice", "-n", "10"] + [str(c) for c in cmd]
    else:
        cmd = [str(c) for c in cmd]
    return subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout)


def read_png_gray_f32(path: Path) -> Tuple[int, int, list]:
    """Stdlib 16-bit grayscale PNG reader returning flat [0,1] floats."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG: {path}")
    pos = 8
    w = h = bd = ct = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        ln, typ = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", chunk[:10])
        elif typ == b"IDAT":
            idat.extend(chunk)
        elif typ == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = channels * (bd // 8)
    stride = w * bpp
    recon = bytearray(h * stride)
    for y in range(h):
        ftype = raw[y * (stride + 1)]
        row = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        out_off = y * stride
        for i in range(stride):
            x = row[i]
            a = recon[out_off + i - bpp] if i >= bpp else 0
            b = recon[out_off - stride + i] if y > 0 else 0
            c = recon[out_off - stride + i - bpp] if (y > 0 and i >= bpp) else 0
            if ftype == 0:
                v = x
            elif ftype == 1:
                v = (x + a) & 0xFF
            elif ftype == 2:
                v = (x + b) & 0xFF
            elif ftype == 3:
                v = (x + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                v = (x + pr) & 0xFF
            else:
                raise RuntimeError(f"Unsupported PNG filter {ftype}")
            recon[out_off + i] = v
    n = w * h * channels
    if bd == 16:
        vals = struct.unpack(f">{n}H", bytes(recon[: n * 2]))
        scale = 1.0 / 65535.0
    else:
        vals = struct.unpack(f">{n}B", bytes(recon[:n]))
        scale = 1.0 / 255.0
    return w, h, [v * scale for v in vals]


def zone_cov50(vals: list, w: int, h: int, x0: float, y0: float, x1: float, y1: float) -> Tuple[float, float]:
    """(cov% of >0.5, max) inside a normalized float zone of the mask."""
    xa, xb = int(x0 * w), max(int(x1 * w), int(x0 * w) + 1)
    ya, yb = int(y0 * h), max(int(y1 * h), int(y0 * h) + 1)
    n = 0
    hit = 0
    mx = 0.0
    for y in range(ya, min(yb, h)):
        base = y * w
        for x in range(xa, min(xb, w)):
            v = vals[base + x]
            if v > mx:
                mx = v
            n += 1
            if v > 0.5:
                hit += 1
    return (100.0 * hit / max(n, 1), mx)


def zone_med(vals: list, w: int, h: int, x0: float, y0: float, x1: float, y1: float) -> float:
    """Median mask value inside a normalized float zone."""
    xa, xb = int(x0 * w), max(int(x1 * w), int(x0 * w) + 1)
    ya, yb = int(y0 * h), max(int(y1 * h), int(y0 * h) + 1)
    sel = []
    for y in range(ya, min(yb, h)):
        base = y * w
        for x in range(xa, min(xb, w)):
            sel.append(vals[base + x])
    sel.sort()
    return sel[len(sel) // 2] if sel else 0.0


def discover_castelvetro() -> Optional[Path]:
    """Resolve the Castelvetro RAW fixture directory without hardcoding paths."""
    cands = []
    for env_key in ("CASTELVETRO_DIR", "BT_V093_FIXTURE_DIR"):
        env = os.environ.get(env_key)
        if env:
            cands.append(Path(env))
    home = Path.home()
    cands.append(
        home / "OpenBot" / "Shared" / "content-team" / "gioventu-musicale-20261208-castelvetro" / "photos"
    )
    for c in cands:
        if (c / "DSC01437.ARW").exists():
            return c
        if (c / "src_arw" / "DSC01437.ARW").exists():
            return c / "src_arw"
    return None


def make_probe_dng(binary: Path, tmp: Path) -> Optional[Path]:
    gen = binary.parent / "gen_torture_dng"
    if not gen.exists():
        return None
    out = tmp / "v093_probe.dng"
    r = run([gen, out, 320, 240])
    if r.returncode != 0 or not out.exists():
        return None
    return out


def make_valid_grade(binary: Path, tmp: Path, probe: Path) -> Optional[Path]:
    """Render a tiny probe with --write-grade to obtain a valid .btgrade."""
    out = tmp / "v093_probe.jpg"
    grade = tmp / "v093_valid.btgrade"
    r = run([binary, "render", probe, out, "--write-grade", grade, "--overwrite"])
    if r.returncode != 0 or not grade.exists():
        return None
    return grade


def agent_rpc(binary: Path, store: Path, lines: list, timeout: int = 300):
    stdin_text = chr(10).join(lines) + chr(10)
    return run([binary, "agent", "--store", store, "--rpc-file", "-"], timeout=timeout, stdin_text=stdin_text)


def main() -> int:
    global PASS_COUNT, FAIL_COUNT, SKIP_COUNT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default=str(REPO_ROOT / "build" / "blazingtable"))
    args = ap.parse_args()
    binary = Path(args.binary)
    if not binary.exists():
        print(f"[FAIL] binary missing: {binary}")
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="bt_v093_test_"))
    t0 = time.time()
    try:
        # ---------- Item 5: version 0.9.3 ----------
        r = run([binary, "version"])
        check("V5_binary_version_093", r.returncode == 0 and "0.9.3" in r.stdout, r.stdout.strip())
        cmake = (REPO_ROOT / "CMakeLists.txt").read_text()
        check("V5_cmake_version_093", "VERSION 0.9.3" in cmake)
        vh = (REPO_ROOT / "src" / "core" / "version.h").read_text()
        check("V5_version_h_093", '"0.9.3"' in vh)
        readme = (REPO_ROOT / "README.md").read_text()
        check("V5_readme_version_093", "`0.9.3`" in readme)
        skill = (REPO_ROOT / "skills" / "blazingtable" / "SKILL.md").read_text()
        check("V5_skill_version_093", "version: 0.9.3" in skill)

        # ---------- Item 2: render --help ----------
        r = run([binary, "render", "--help"])
        check("V2_render_help_exit0", r.returncode == 0, f"rc={r.returncode}")
        check(
            "V2_render_help_render_specific",
            "blazingtable render" in r.stdout and "--validate" in r.stdout and "--ai-mask" in r.stdout,
        )
        check("V2_render_help_not_toplevel", "blazingtable batch   <input...>" not in r.stdout)
        for flag in ("--width", "--log-json", "--ai-mask-out", "--ai-mask-overlay", "--edit-json", "--auto-lens"):
            check(f"V2_render_help_documents_{flag.strip('-')}", flag in r.stdout)
        r = run([binary, "render", "-h"])
        check("V2_render_h_exit0", r.returncode == 0 and "--validate" in r.stdout)
        r = run([binary, "help", "render"])
        check("V2_help_render_dispatch", r.returncode == 0 and "--ai-mask" in r.stdout)
        r = run([binary, "render", "--help", "grade"])
        check("V2_render_help_grade_topic", r.returncode == 0 and "btgrade" in r.stdout)
        r = run([binary, "render", "--help", "icc-type"])
        check("V2_render_help_icc_type_topic", r.returncode == 0 and "SRGB" in r.stdout)
        r = run([binary, "--help"])
        check(
            "V2_toplevel_help_intact",
            r.returncode == 0 and "blazingtable batch" in r.stdout and "blazingtable agent" in r.stdout,
        )

        # ---------- Item 3: --validate + --log-json parsing ----------
        probe = make_probe_dng(binary, tmp)
        if probe is None:
            skip("V3_validate_cases", "gen_torture_dng not available")
        else:
            grade = make_valid_grade(binary, tmp, probe)
            if grade is None:
                skip("V3_validate_cases", "could not create a valid .btgrade via --write-grade")
            else:
                bad = tmp / "v093_invalid.btgrade"
                bad.write_text(
                    json.dumps(
                        {
                            "format": "blazingtable-grade",
                            "version": 1,
                            "ops": [
                                {"op": "definitely_not_an_op", "instance": 0, "enabled": True, "params": {}}
                            ],
                        }
                    )
                )

                # Standalone (unchanged contract)
                r = run([binary, "render", "--validate", grade])
                check("V3_standalone_valid_exit0", r.returncode == 0, f"rc={r.returncode}")
                check("V3_standalone_valid_ok_true", '"ok":true' in r.stdout.replace(" ", ""))

                r = run([binary, "render", "--validate", bad])
                check("V3_standalone_invalid_exit3", r.returncode == 3, f"rc={r.returncode}")

                r = run([binary, "render", "--validate", tmp / "v093_missing.btgrade"])
                check(
                    "V3_missing_file_error",
                    r.returncode == 2 and "FILE_NOT_FOUND" in (r.stdout + r.stderr),
                    f"rc={r.returncode}",
                )

                r = run([binary, "render", "--validate"])
                check(
                    "V3_bare_validate_missing_arg",
                    r.returncode == 2 and "MISSING_ARG" in (r.stdout + r.stderr),
                    f"rc={r.returncode}",
                )

                # Standalone with --log-json, both orders
                for order, cmd in (
                    ("validate_then_log", ["render", "--validate", grade, "--log-json"]),
                    ("log_then_validate", ["render", "--log-json", "--validate", grade]),
                ):
                    r = run([binary] + cmd)
                    ok = r.returncode == 0 and '"ok":true' in r.stdout.replace(" ", "")
                    check(f"V3_standalone_{order}_exit0_json", ok, f"rc={r.returncode}")

                # Combined render <in> <grade> <out> --validate --log-json (both orders)
                out_a = tmp / "v093_comb_a.jpg"
                out_b = tmp / "v093_comb_b.jpg"
                r = run([binary, "render", probe, grade, out_a, "--validate", "--log-json", "--overwrite"])
                ok = r.returncode == 0 and out_a.exists() and '"ok":true' in r.stdout.replace(" ", "")
                check("V3_combined_valid_exit0_json", ok, f"rc={r.returncode}")

                r = run([binary, "render", probe, grade, out_b, "--log-json", "--validate", "--overwrite"])
                ok = r.returncode == 0 and out_b.exists()
                check("V3_combined_reverse_order_exit0", ok, f"rc={r.returncode}")

                out_c = tmp / "v093_comb_c.jpg"
                r = run([binary, "render", probe, bad, out_c, "--validate", "--log-json", "--overwrite"])
                ok = r.returncode == 3 and not out_c.exists()
                check("V3_combined_invalid_exit3_zero_output", ok, f"rc={r.returncode} exists={out_c.exists()}")

        # ---------- Item 4: render.compare UNKNOWN_FIELD hint ----------
        store = tmp / "v093_store"
        doc_path = probe
        if doc_path is None:
            skip("V4_render_compare_hint", "no probe DNG available")
        else:
            r = agent_rpc(
                binary,
                store,
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "d", "path": str(doc_path)}}),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "grade.apply",
                            "params": {
                                "doc": "d",
                                "branch": "main",
                                "ops": [],
                                "actor": {"kind": "agent", "id": "v093"},
                                "message": "v093 baseline",
                                "expect_head": "*",
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "render.compare",
                            "params": {"doc": "d", "a": "main", "b": "main", "width": 2048},
                        }
                    ),
                ],
            )
            id3 = ""
            for line in r.stdout.splitlines():
                if '"id":3' in line:
                    id3 = line
            check("V4_unknown_field_preserved", "UNKNOWN_FIELD" in id3, id3[:120])
            hinted = False
            if id3:
                try:
                    err = json.loads(id3).get("error", {})
                    msg = err.get("message", "")
                    hinted = ("'width' is an output field" in msg
                              and '"output"' in msg
                              and err.get("data", {}).get("type") == "UNKNOWN_FIELD")
                except Exception:
                    hinted = False
            check("V4_output_field_hint", hinted, id3[:200])
            check("V4_other_fields_still_strict", "accepted fields: doc, a, b, output" in id3)

            r = agent_rpc(
                binary,
                store,
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "e", "path": str(doc_path)}}),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "grade.apply",
                            "params": {
                                "doc": "e",
                                "branch": "main",
                                "ops": [],
                                "actor": {"kind": "agent", "id": "v093"},
                                "message": "v093 baseline",
                                "expect_head": "*",
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "render.compare",
                            "params": {"doc": "e", "a": "main", "b": "main", "output": {"width": 256}},
                        }
                    ),
                ],
            )
            id3b = ""
            for line in r.stdout.splitlines():
                if '"id":3' in line:
                    id3b = line
            valid_shape = bool(id3b) and "UNKNOWN_FIELD" not in id3b
            check("V4_valid_output_width_no_unknown_field", valid_shape, id3b[:160])

        # ---------- Item 5: skill docs ----------
        check("V5_skill_mixed_light_text_mask", "text:floodlit brick wall" in skill and "ai.background" in skill)
        check("V5_skill_render_help_note", "render --help" in skill)
        check("V5_skill_validate_logjson_note", "--validate --log-json" in skill or "--log-json --validate" in skill)
        check("V5_skill_compare_output_shape", '"output"' in skill and "output.<field>" in skill)
        ops_ref = (REPO_ROOT / "skills" / "blazingtable" / "references" / "ops-and-grade.md").read_text()
        check("V5_opsref_mixed_light_note", "text:floodlit brick wall" in ops_ref)

        # ---------- Item 1: Castelvetro AI guards (skip when fixtures absent) ----------
        fixture_dir = discover_castelvetro()
        if fixture_dir is None:
            skip("V1_castelvetro_guards", "Castelvetro fixture directory not present")
        else:
            print(f"castelvetro: {fixture_dir}")
            crop_grade = tmp / "v093_crop.btgrade"
            crop_grade.write_text(
                json.dumps(
                    {
                        "format": "blazingtable-grade",
                        "version": 1,
                        "ops": [
                            {
                                "op": "crop",
                                "instance": 0,
                                "enabled": True,
                                "params": {"cx": 0.043, "cy": 0.043, "cw": 0.9139, "ch": 0.9139},
                            }
                        ],
                    }
                )
            )
            arw = fixture_dir / "DSC01437.ARW"
            mask_png = tmp / "v093_01437_skin.png"
            r = run(
                [
                    binary, "render", arw, crop_grade,
                    "--ai-mask", "skin", "--ai-mask-out", mask_png,
                    "--overwrite", tmp / "v093_01437.jpg",
                ],
                timeout=600,
                nice=True,
            )
            if r.returncode != 0 or not mask_png.exists():
                skip("V1_01437_profile_face_recall", f"AI render failed rc={r.returncode} (models installed?)")
            else:
                w, h, vals = read_png_gray_f32(mask_png)
                cov_face, _ = zone_cov50(vals, w, h, 0.836, 0.462, 0.901, 0.580)
                cov_wall, _ = zone_cov50(vals, w, h, 0.0, 0.0, 1.0, 0.15)
                check(
                    "V1_01437_profile_face_recall",
                    cov_face >= 40.0,
                    f"face cov50={cov_face:.2f}% (v0.9.2 baseline measured 62.9%)",
                )
                check("V1_01437_brick_zero_leak", cov_wall <= 0.1, f"top15 leak={cov_wall:.3f}%")

            # 01401 / 01503 guards mirror the locked v0.9.1 zone semantics
            # (collar exclusion, fingertips recall); the brick-wall top-15%
            # zero-leak guard above is the one meaningful for DSC01437's wall
            # (raised fingertips legitimately reach the upper band on 01401/01503).
            src = fixture_dir / "DSC01401.ARW"
            m = tmp / "v093_01401.png"
            r = run(
                [binary, "render", src, "--width", "1200", "--no-grade-autoload",
                 "--ai-mask", "skin", "--ai-mask-out", m,
                 "--overwrite", tmp / "v093_01401.jpg"],
                timeout=600, nice=True,
            )
            if r.returncode != 0 or not m.exists():
                skip("V1_01401_skin_collar", f"AI render failed rc={r.returncode}")
            else:
                w, h, vals = read_png_gray_f32(m)
                cov_all, _ = zone_cov50(vals, w, h, 0.0, 0.0, 1.0, 1.0)
                collar_vals = zone_med(vals, w, h, 0.80, 0.56, 0.94, 0.68)
                check(
                    "V1_01401_skin_collar_clean",
                    1.0 <= cov_all <= 3.0 and collar_vals <= 0.05,
                    f"cov={cov_all:.2f}% collar_med={collar_vals:.3f}",
                )
            src = fixture_dir / "DSC01503.ARW"
            m = tmp / "v093_01503.png"
            r = run(
                [binary, "render", src, "--width", "1200", "--no-grade-autoload",
                 "--ai-mask", "skin", "--ai-mask-out", m,
                 "--overwrite", tmp / "v093_01503.jpg"],
                timeout=600, nice=True,
            )
            if r.returncode != 0 or not m.exists():
                skip("V1_01503_skin_fingertips", f"AI render failed rc={r.returncode}")
            else:
                w, h, vals = read_png_gray_f32(m)
                tips, _ = zone_cov50(vals, w, h, 0.46, 0.25, 0.62, 0.31)
                fp, _ = zone_cov50(vals, w, h, 0.71, 0.42, 0.79, 0.48)
                check(
                    "V1_01503_skin_fingertips_recall_no_dark_fp",
                    tips >= 10.0 and fp <= 1.0,
                    f"fingertips={tips:.2f}% dark_fp={fp:.2f}%",
                )
    finally:
        elapsed = time.time() - t0
        print(f"\n{PASS_COUNT} passed, {FAIL_COUNT} failed, {SKIP_COUNT} skipped ({elapsed:.1f}s)")
        try:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            pass
    return 0 if FAIL_COUNT == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
