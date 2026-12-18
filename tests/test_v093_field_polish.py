#!/usr/bin/env python3
"""Blazingtable v0.9.3 Production Field-Notes Polish regression suite.

Zero hardcoded local paths (fixture RAW directories resolve via CASTELVETRO_DIR /
BT_V093_FIXTURE_DIR / $HOME auto-discovery and are skipped gracefully when absent):
  - Item 5: version parity across binary, CMake, version.h, README and the agent skill
  - Item 2: dedicated render --help / render -h / help render subcommand usage
  - Item 3: render --validate + --log-json combined flag parsing (all orderings,
    invalid/missing-file cases, combined pre-Metal grade validation)
  - Item 4: render.compare actionable UNKNOWN_FIELD hint pointing at output.<field>
  - Item 5: skills/blazingtable mixed-light text: mask guidance + CLI/RPC notes
  - Item 1: DSC01437 right-edge profile-face ai.skin recall regression guard and
    DSC01401/DSC01503 zero brick-wall leak guards (serial CoreML, <= 2 concurrent renders)
  - Phase 1b: ashift/lens-aligned AI masks (Stage 2.5 geometry shared with
    ai_mask_preview_sample_f4 / ai_mask_sensor_refine_f4) + GRADE_UNSUPPORTED_OP
    diagnostic code closing the P6 --validate regression
    - Phase 1c: canonical sensor-space ai_mask export stays healthy under any
      Stage 2.5 ashift/lens warp (R1 blocker B-1 uniform-struct misalignment)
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
        # ---------- Item 5: single-source version parity (no hardcoded release literal) ----------
        cmake = (REPO_ROOT / "CMakeLists.txt").read_text()
        cmake_version = btio.project_version()
        check("V5_cmake_version", bool(cmake_version) and f"VERSION {cmake_version}" in cmake, cmake_version)
        r = run([binary, "version"])
        check("V5_binary_version_parity", r.returncode == 0 and f" {cmake_version} " in r.stdout, r.stdout.strip())
        vh = (REPO_ROOT / "src" / "core" / "version.h").read_text()
        check("V5_version_h_parity", f'"{cmake_version}"' in vh)
        readme = (REPO_ROOT / "README.md").read_text()
        check("V5_readme_version_parity", f"`{cmake_version}`" in readme)
        skill = (REPO_ROOT / "skills" / "blazingtable" / "SKILL.md").read_text()
        check("V5_skill_version_parity", f"version: {cmake_version}" in skill)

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
                # P6 regression: the diagnostic must name itself in the GRADE_
                # namespace while still containing UNSUPPORTED_OP (P1 grep).
                try:
                    vdoc = json.loads(r.stdout)
                    vdiags = vdoc.get("diagnostics") or []
                except Exception:
                    vdiags = []
                codes = [d.get("code", "") for d in vdiags if isinstance(d, dict)]
                check(
                    "V3_unsupported_op_grade_code",
                    bool(codes) and any(c == "GRADE_UNSUPPORTED_OP" for c in codes) and
                    all("UNSUPPORTED_OP" in c for c in codes),
                    f"codes={codes}",
                )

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

                # ---------- Phase 1b: ashift-aligned AI mask geometry ----------
                # Photo Editor's real v8 grade = ashift rotation 1.5 + crop
                # .043/.9139. With the un-rotated (v0.9.2) mask the flat-cap
                # man's brim / pom-pom beanie band soak up false mask spill
                # while the lower chins stay unmasked; the ashift-aligned mask
                # must invert that (measured on the real v8 fixture: brim
                # 51.5% -> 37.8%, face 15.8% -> 22.8%, jaw 0.95% -> 4.7%).
                def _grade_with(rotation: float) -> Path:
                    g = tmp / f"v093_ashift_{rotation}.btgrade"
                    ops = []
                    if rotation is not None:
                        ops.append({"op": "ashift", "instance": 0, "enabled": True,
                                    "params": {"rotation": rotation}})
                    ops.append({"op": "crop", "instance": 0, "enabled": True,
                                "params": {"cx": 0.043, "cy": 0.043, "cw": 0.9139, "ch": 0.9139}})
                    g.write_text(json.dumps({"format": "blazingtable-grade", "version": 1, "ops": ops}))
                    return g

                def _mask_for(grade: Path, name: str):
                    mpath = tmp / f"v093_{name}.png"
                    rr = run(
                        [binary, "render", arw, grade,
                         "--width", "1200", "--ai-mask", "skin", "--ai-mask-out", mpath,
                         "--overwrite", tmp / f"v093_{name}.jpg"],
                        timeout=600, nice=True,
                    )
                    if rr.returncode != 0 or not mpath.exists():
                        return None
                    mw, mh, mvals = read_png_gray_f32(mpath)
                    return (mw, mh, mvals, mpath)

                rot0 = _mask_for(_grade_with(0.0), "ashift_rot0")
                v8 = _mask_for(_grade_with(1.5), "ashift_rot15")
                cropW = _mask_for(crop_grade, "crop_w1200")
                if rot0 is None or v8 is None or cropW is None:
                    skip("V1_01437_ashift_alignment", "AI render failed (models installed?)")
                else:
                    (w0, h0, v0, p0), (w8, h8, v8v, p8) = rot0, v8
                    # Zero-rotation identity: ashift enabled but rotation 0 must
                    # take the identity-geometry path and reproduce the crop-only
                    # mask bit-exactly (0 LSB) at the same output geometry.
                    check(
                        "V1_01437_ashift_zero_identity",
                        p0.read_bytes() == cropW[3].read_bytes(),
                        "rot0 mask != crop-only mask (same --width geometry)",
                    )
                    brim0, _ = zone_cov50(v0, w0, h0, 0.830, 0.405, 0.905, 0.455)
                    brim8, _ = zone_cov50(v8v, w8, h8, 0.830, 0.405, 0.905, 0.455)
                    face0, _ = zone_cov50(v0, w0, h0, 0.836, 0.462, 0.901, 0.580)
                    face8, _ = zone_cov50(v8v, w8, h8, 0.836, 0.462, 0.901, 0.580)
                    jaw0, _ = zone_cov50(v0, w0, h0, 0.840, 0.500, 0.900, 0.560)
                    jaw8, _ = zone_cov50(v8v, w8, h8, 0.840, 0.500, 0.900, 0.560)
                    wall8, _ = zone_cov50(v8v, w8, h8, 0.0, 0.0, 1.0, 0.15)
                    check(
                        "V1_01437_ashift_cap_brim_spill_drops",
                        brim8 <= brim0 - 5.0,
                        f"aligned={brim8:.2f}% unrotated={brim0:.2f}% (v8 fixture measured 51.5->37.8)",
                    )
                    check(
                        "V1_01437_ashift_face_coverage_rises",
                        face8 >= face0 + 3.0 and jaw8 >= jaw0 + 2.0,
                        f"face {face0:.2f}->{face8:.2f}% jaw {jaw0:.2f}->{jaw8:.2f}% (measured 15.8->22.8 / 0.95->4.7)",
                    )
                    check("V1_01437_ashift_brick_zero_leak", wall8 <= 0.1, f"top15 leak={wall8:.3f}%")

            # ---------- Phase 1b: synthetic ashift rotation response ----------
            # Fast engine-level check that the AI preview snapshot actually
            # follows Stage 2.5 rotation: the rot-6 mask must differ from the
            # rot-0 mask well beyond SAM jitter, and rot-0 must be byte-stable
            # across two renders of the same grade (cache determinism).
            if probe is not None:
                def _probe_mask(rotation):
                    g = tmp / f"v093_probe_ashift_{rotation}.btgrade"
                    ops = []
                    if rotation is not None:
                        ops.append({"op": "ashift", "instance": 0, "enabled": True,
                                    "params": {"rotation": rotation}})
                    g.write_text(json.dumps({"format": "blazingtable-grade", "version": 1, "ops": ops}))
                    mpath = tmp / f"v093_probe_ashift_{rotation}.png"
                    rr = run(
                        [binary, "render", probe, g,
                         "--width", "640", "--ai-mask", "subject", "--ai-mask-out", mpath,
                         "--overwrite", tmp / f"v093_probe_ashift_{rotation}.jpg"],
                        timeout=600, nice=True,
                    )
                    if rr.returncode != 0 or not mpath.exists():
                        return None
                    return mpath.read_bytes()

                pm0 = _probe_mask(0.0)
                pm6 = _probe_mask(6.0)
                if pm0 is None or pm6 is None:
                    skip("V1_synth_ashift_rotation_response", "AI render failed (models installed?)")
                else:
                    wsm, hsm, sm0 = read_png_gray_f32(tmp / "v093_probe_ashift_0.0.png")
                    _, _, sm6 = read_png_gray_f32(tmp / "v093_probe_ashift_6.0.png")
                    mass0 = sum(sm0) / max(len(sm0), 1)
                    if mass0 < 0.001 and sum(sm6) / max(len(sm6), 1) < 0.001:
                        skip("V1_synth_ashift_rotation_response", "probe DNG has no subject detection")
                    else:
                        diff = sum(abs(a - b) for a, b in zip(sm0, sm6)) / max(len(sm0), 1)
                        check(
                            "V1_synth_ashift_rotation_response",
                            diff >= 0.005,
                            f"mean|mask6-mask0|={diff:.4f} (0 would mean the preview ignored ashift)",
                        )
                        check(
                            "V1_synth_ashift_rot0_determinism",
                            pm0 == _probe_mask(0.0),
                            "same grade+geo must reproduce the identical mask (geo key + frame key stable)",
                        )

            # ---------- Phase 1c: canonical sensor-space export under Stage 2.5 warp (R1 blocker B-1) ----------
            # B-1 root cause: an 8-byte host/Metal uniform-struct misalignment
            # (geo_row0 at host offset 120 vs MSL float4-aligned 128) scrambled the
            # inverse homography, so the canonical sensor matte (ai_mask
            # export_png / --ai-mask-out without --width) came out all-zero
            # whenever ANY ashift/lens warp was active. The canonical sensor
            # export must stay a healthy 7030x4688 matte tracking the warped
            # subject in BOTH forms, while the unwarped control stays healthy.
            src1401 = fixture_dir / "DSC01401.ARW"

            def _audit_counts(stdout_text):
                nan = inf = None
                for line in stdout_text.splitlines():
                    s = line.strip()
                    if s.startswith("{"):
                        try:
                            a = json.loads(s).get("audit") or {}
                        except Exception:
                            continue
                        if "nan_count" in a:
                            nan, inf = a.get("nan_count"), a.get("inf_count")
                return nan, inf

            def _mad(a, b):
                n = min(len(a), len(b))
                return sum(abs(x - y) for x, y in zip(a, b)) / max(n, 1)

            def _centroid(vals, w, h):
                sx = sy = sw = 0.0
                for y in range(h):
                    base = y * w
                    for x in range(w):
                        v = vals[base + x]
                        if v > 0.5:
                            sx += x
                            sy += y
                            sw += 1.0
                if not sw:
                    return None
                return (sx / sw / w, sy / sw / h)

            def _cov50(vals, w, h):
                cov, _ = zone_cov50(vals, w, h, 0.0, 0.0, 1.0, 1.0)
                return cov

            def _sensor_cli(grade_ops, name):
                """CLI canonical export: --ai-mask-out WITHOUT --width (sensor space)."""
                g = tmp / f"v093_b1_{name}.btgrade"
                g.write_text(json.dumps({"format": "blazingtable-grade", "version": 1, "ops": grade_ops}))
                mpath = tmp / f"v093_b1_{name}.png"
                rr = run(
                    [binary, "render", src1401, g, "--ai-mask", "skin", "--ai-mask-out", mpath,
                     "--no-grade-autoload", "--log-json", "--overwrite", tmp / f"v093_b1_{name}.jpg"],
                    timeout=600, nice=True,
                )
                if rr.returncode != 0 or not mpath.exists():
                    return None
                mw, mh, mvals = read_png_gray_f32(mpath)
                return (mw, mh, mvals, rr.stdout)

            def _sensor_op(grade_ops, name):
                """Op-form canonical export: ai_mask export_png (sensor space)."""
                mpath = tmp / f"v093_b1_{name}.png"
                spec = tmp / f"v093_b1_{name}.json"
                spec.write_text(json.dumps({
                    "version": 1,
                    "ops": grade_ops + [
                        {"op": "ai_mask", "instance": 0, "enabled": True,
                         "params": {"mode": "skin", "export_png": str(mpath)}}
                    ],
                }))
                rr = run(
                    [binary, "render", src1401, tmp / f"v093_b1_{name}.jpg", "--edit-json", spec,
                     "--no-grade-autoload", "--log-json", "--overwrite"],
                    timeout=600, nice=True,
                )
                if rr.returncode != 0 or not mpath.exists():
                    return None
                mw, mh, mvals = read_png_gray_f32(mpath)
                return (mw, mh, mvals, rr.stdout)

            ctrl = _sensor_cli([], "ctrl")
            rot05 = _sensor_op(
                [{"op": "ashift", "instance": 0, "enabled": True, "params": {"rotation": 0.5}}],
                "rot05",
            )
            lensk1 = _sensor_cli(
                [{"op": "lens", "instance": 0, "enabled": True, "params": {"k1": 0.01}}],
                "lensk1",
            )
            combo_ops = [
                {"op": "ashift", "instance": 0, "enabled": True, "params": {"rotation": 6.0}},
                {"op": "lens", "instance": 0, "enabled": True, "params": {"k1": 0.12, "k2": -0.03}},
            ]
            combo = _sensor_cli(combo_ops, "combo")
            # Output-space twin of the combined grade (same geometry, --width 1200)
            # for the sensor/output cov50 ratio check.
            combo_grade = tmp / "v093_b1_combo.btgrade"
            combo_grade.write_text(json.dumps({"format": "blazingtable-grade", "version": 1, "ops": combo_ops}))
            out_m = tmp / "v093_b1_combo_out.png"
            rr_out = run(
                [binary, "render", src1401, combo_grade, "--width", "1200", "--ai-mask", "skin",
                 "--ai-mask-out", out_m, "--no-grade-autoload", "--overwrite", tmp / "v093_b1_combo_out.jpg"],
                timeout=600, nice=True,
            )
            out_ok = rr_out.returncode == 0 and out_m.exists()
            out_mv = read_png_gray_f32(out_m) if out_ok else (0, 0, [])

            if ctrl is None or rot05 is None or lensk1 is None or combo is None:
                skip("V1c_sensor_export_warp_B1", "AI render failed (models installed?)")
            else:
                check(
                    "V1c_sensor_export_sizes",
                    all(m is not None and (m[0], m[1]) == (7030, 4688) for m in (ctrl, rot05, lensk1, combo)),
                    f"ctrl={ctrl[0]}x{ctrl[1]} rot05={rot05[0]}x{rot05[1]} "
                    f"lensk1={lensk1[0]}x{lensk1[1]} combo={combo[0]}x{combo[1]}",
                )

                # (1) ashift rotation 0.5 alone via the ai_mask export_png op form
                nan1, inf1 = _audit_counts(rot05[3])
                cov1 = _cov50(rot05[2], rot05[0], rot05[1])
                check("V1c_rot05_nonzero", max(rot05[2]) >= 0.99 and cov1 > 0.005,
                      f"max={max(rot05[2]):.3f} cov50={cov1:.3f}%")
                check("V1c_rot05_finite", nan1 == 0 and inf1 == 0, f"nan={nan1} inf={inf1}")
                check("V1c_rot05_differs_unwarped", _mad(rot05[2], ctrl[2]) >= 1e-4,
                      f"mad_vs_unwarped={_mad(rot05[2], ctrl[2]):.5f}")

                # (2) lens k1 0.01 alone via the CLI --ai-mask-out (no --width) form
                nan2, inf2 = _audit_counts(lensk1[3])
                cov2 = _cov50(lensk1[2], lensk1[0], lensk1[1])
                check("V1c_lensk1_nonzero", max(lensk1[2]) >= 0.99 and cov2 > 0.005,
                      f"max={max(lensk1[2]):.3f} cov50={cov2:.3f}%")
                check("V1c_lensk1_finite", nan2 == 0 and inf2 == 0, f"nan={nan2} inf={inf2}")

                # (3) combined ashift rotation 6.0 + lens k1 0.12 / k2 -0.03
                nan3, inf3 = _audit_counts(combo[3])
                cov3 = _cov50(combo[2], combo[0], combo[1])
                check("V1c_combo_nonzero", max(combo[2]) >= 0.99 and cov3 > 0.005,
                      f"max={max(combo[2]):.3f} cov50={cov3:.3f}%")
                check("V1c_combo_finite", nan3 == 0 and inf3 == 0, f"nan={nan3} inf={inf3}")
                cen = _centroid(combo[2], combo[0], combo[1])
                check(
                    "V1c_combo_centroid_tracks_subject",
                    cen is not None and 0.05 <= cen[0] <= 0.95 and 0.05 <= cen[1] <= 0.95,
                    f"centroid={cen}",
                )
                check("V1c_combo_differs_unwarped", _mad(combo[2], ctrl[2]) >= 1e-4,
                      f"mad_vs_unwarped={_mad(combo[2], ctrl[2]):.5f}")
                if out_ok:
                    cov_o = _cov50(out_mv[2], out_mv[0], out_mv[1])
                    ratio = cov3 / cov_o if cov_o > 0 else 0.0
                    check("V1c_combo_cov_ratio_output", 0.25 <= ratio <= 4.0,
                          f"sensor={cov3:.3f}% output={cov_o:.3f}% ratio={ratio:.2f}")
                else:
                    check("V1c_combo_cov_ratio_output", False, "output-space render failed")

                # (4) unwarped control stays healthy
                nan4, inf4 = _audit_counts(ctrl[3])
                cov4 = _cov50(ctrl[2], ctrl[0], ctrl[1])
                check("V1c_ctrl_healthy", max(ctrl[2]) >= 0.99 and cov4 > 0.01,
                      f"max={max(ctrl[2]):.3f} cov50={cov4:.3f}%")
                check("V1c_ctrl_finite", nan4 == 0 and inf4 == 0, f"nan={nan4} inf={inf4}")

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
