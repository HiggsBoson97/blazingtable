#!/usr/bin/env python3
"""Wave 2 behavioral oracles (CI-safe: no CoreML weights required).

Every check drives the shipped `build/blazingtable` binary and asserts a contract
an external caller can observe, never an internal helper:

  1. EXIF 1/3/6/8 spatial rotation — an asymmetric 16-bit TIFF (bright marker in
     the sensor top-left quadrant, EXIF Orientation tag 274) must land upright
     where the EXIF spec says: 1 top-left, 3 bottom-right, 6 top-right,
     8 bottom-left, with the upright frame transposed for 6/8. The upright
     outputs must additionally be exact pixel permutations of each other.
  2. Forced ByteBudget — `batch --parallel 2 --budget-mb 2` on four real DNGs
     must throttle, drain, exit 0 and write byte-identical files to the
     unconstrained run (no deadlock, no dropped frame, no differing pixel).
  3. Strict JSON under a missing-model environment — `BLAZINGTABLE_MODELS` set
     to an empty directory, every subcommand's stdout must parse as JSON (zero
     CoreML/E5RT leakage) and exit codes must match the documented contract.
  4. PNG16 `iCCP` + `eXIf` chunks — present, CRC-valid and decodable on BOTH a
     flat synthetic export and a noisy synthetic export.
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


def run(cmd, timeout=300, env=None):
    p = subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                       timeout=timeout, env=env)
    return p.returncode, p.stdout, p.stderr


# ---------------------------------------------------------------------------
# 1. EXIF 1/3/6/8 spatial rotation
# ---------------------------------------------------------------------------
def write_tiff_rgb16(path: Path, w: int, h: int, scene, orientation: int) -> Path:
    """Minimal little-endian baseline TIFF, 16-bit RGB, EXIF Orientation (274)."""
    header = b"II" + struct.pack("<H", 42) + struct.pack("<I", 8)
    buf = bytearray()
    for y in range(h):
        for x in range(w):
            r, g, b = scene(x, y)
            buf += struct.pack("<HHH", r, g, b)
    tags = [
        (256, 4, 1, w), (257, 4, 1, h), (258, 3, 3, 0), (259, 3, 1, 1),
        (262, 3, 1, 2), (273, 4, 1, 0), (274, 3, 1, orientation), (277, 3, 1, 3),
        (278, 4, 1, h), (279, 4, 1, len(buf)), (284, 3, 1, 1),
    ]
    tags.sort()
    n = len(tags)
    bps_off = 8 + 2 + n * 12 + 4
    strip_off = bps_off + 6
    out = bytearray(header) + struct.pack("<H", n)
    for tid, typ, count, value in tags:
        if tid == 258:
            value = bps_off
        if tid == 273:
            value = strip_off
        out += struct.pack("<HHI", tid, typ, count)
        if typ == 3 and count == 1:
            out += struct.pack("<HH", value, 0)
        else:
            out += struct.pack("<I", value)
    out += struct.pack("<I", 0) + struct.pack("<HHH", 16, 16, 16) + buf
    path.write_bytes(bytes(out))
    return path


def luma_grid(path: Path):
    w, h, ch, s = btio.png_pixels16(path)
    grid = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * ch
            grid[y][x] = 0.2126 * s[i] + 0.7152 * s[i + 1] + 0.0722 * s[i + 2]
    return w, h, grid


def marker_centroid(grid, w, h):
    xs, ys = [], []
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            if grid[y][x] > 30000:
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    return sum(xs) / len(xs) / (w - 1), sum(ys) / len(ys) / (h - 1)


def rotate_grid(grid, mode):
    """Exact 90-degree permutation of a luma grid (no resampling)."""
    h, w = len(grid), len(grid[0])
    if mode == 180:
        return [list(reversed(row)) for row in reversed(grid)]
    if mode == "cw":     # rotate 90 degrees clockwise
        return [[grid[h - 1 - y][x] for y in range(h)] for x in range(w)]
    if mode == "ccw":    # rotate 90 degrees counter-clockwise
        return [[grid[y][w - 1 - x] for y in range(h)] for x in range(w)]
    raise ValueError(mode)


def test_exif_rotation(tmp: Path) -> None:
    W, H = 240, 160

    def scene(x, y):
        if x < W // 4 and y < H // 4:
            return (60000, 50000, 40000)
        return (12000, 12000, 12000)

    # EXIF orientation -> where the sensor top-left marker must land upright:
    # 1 stays top-left, 3 rotates 180 (bottom-right), 6 rotates 90 CW
    # (top-right), 8 rotates 270 CW (bottom-left).
    expect = {1: (0.12, 0.12), 3: (0.87, 0.87), 6: (0.87, 0.12), 8: (0.12, 0.87)}
    expect_dims = {1: (W, H), 3: (W, H), 6: (H, W), 8: (H, W)}
    grids = {}
    for orient in (1, 3, 6, 8):
        src = write_tiff_rgb16(tmp / f"orient{orient}.tif", W, H, scene, orient)
        out = tmp / f"orient{orient}.png"
        rc, _, err = run([CLI, "render", src, out, "--overwrite", "--log-json"])
        check(f"exif{orient}_renders", rc == 0 and out.is_file(), err[-200:])
        if rc != 0:
            continue
        w, h, grid = luma_grid(out)
        grids[orient] = grid
        check(f"exif{orient}_upright_frame", (w, h) == expect_dims[orient], f"{w}x{h}")
        c = marker_centroid(grid, w, h)
        exp = expect[orient]
        ok = c is not None and abs(c[0] - exp[0]) < 0.08 and abs(c[1] - exp[1]) < 0.08
        check(f"exif{orient}_marker_upright_quadrant", ok, f"centroid={c} expected~{exp}")

    if all(o in grids for o in (1, 3, 6, 8)):
        # The upright frames must be pure 90-degree permutations of each other:
        # no resampling blur, no half-pixel shift, at most a 1-LSB rounding
        # difference from the float rotation path.
        base = grids[1]
        for label, mode, orient in (("exif3_rotates_180", 180, 3),
                                    ("exif6_rotates_90cw", "cw", 6),
                                    ("exif8_rotates_90ccw", "ccw", 8)):
            rotated = rotate_grid(base, mode)
            other = grids[orient]
            worst = 0.0
            dims_ok = len(rotated) == len(other) and len(rotated[0]) == len(other[0])
            if dims_ok:
                for ra, rb in zip(rotated, other):
                    for va, vb in zip(ra, rb):
                        d = abs(va - vb)
                        if d > worst:
                            worst = d
            check(label, dims_ok and worst <= 1.05, f"max_luma_diff={worst:.1f}")


# ---------------------------------------------------------------------------
# 2. Forced ByteBudget in batch
# ---------------------------------------------------------------------------
def test_forced_byte_budget(tmp: Path) -> None:
    inputs = []
    for i in range(4):
        dng = tmp / f"budget{i}.dng"
        r = btio.run_plain([GEN, dng, "1600", "1200"])
        assert r.returncode == 0, r.stderr
        inputs.append(str(dng))
    free_dir = tmp / "budget_free"
    tiny_dir = tmp / "budget_tiny"
    free_dir.mkdir()
    tiny_dir.mkdir()

    rc, out, err = run([CLI, "batch", *inputs, str(free_dir), "--parallel", "2",
                        "--width", "800", "--out-ext", "png", "--json"], timeout=600)
    rep_free = json.loads(out) if rc == 0 else {}
    check("batch_unconstrained_ok",
          rc == 0 and rep_free.get("photos_ok") == 4 and rep_free.get("photos_total") == 4,
          f"rc={rc} {err[-200:]}")

    # A 2 MiB decode/export ByteBudget cannot hold one RAW or one 800px PNG,
    # so every acquire must wait for the previous release: this is the
    # throttle-and-drain path that would deadlock if a release were missed.
    rc, out, err = run([CLI, "batch", *inputs, str(tiny_dir), "--parallel", "2",
                        "--width", "800", "--out-ext", "png", "--budget-mb", "2",
                        "--json"], timeout=600)
    rep_tiny = json.loads(out) if rc == 0 else {}
    check("batch_tiny_budget_ok",
          rc == 0 and rep_tiny.get("photos_ok") == 4 and rep_tiny.get("photos_total") == 4,
          f"rc={rc} {err[-300:]}")
    check("batch_tiny_budget_reports_rss",
          rep_tiny.get("peak_rss_mb", 0) > 0, rep_tiny.get("peak_rss_mb"))

    if rep_free.get("photos_ok") == 4 and rep_tiny.get("photos_ok") == 4:
        same = True
        detail = ""
        for dng in inputs:
            name = Path(dng).stem + ".png"
            a, b = free_dir / name, tiny_dir / name
            if not (a.is_file() and b.is_file()):
                same, detail = False, f"missing {name}"
                break
            if btio.sha256_file(a) != btio.sha256_file(b):
                same, detail = False, f"differs {name}"
                break
        check("tiny_budget_outputs_byte_identical", same, detail)

    # Invalid budget value is a usage error, not a silent default.
    rc, _, err = run([CLI, "batch", *inputs[:2], str(tiny_dir), "--budget-mb", "-1"], timeout=60)
    check("batch_budget_mb_rejects_negative", rc == 2, f"rc={rc} {err[-120:]}")


# ---------------------------------------------------------------------------
# 3. Strict JSON stdout under a missing-model environment
# ---------------------------------------------------------------------------
def test_strict_json_missing_models(tmp: Path) -> None:
    empty_models = tmp / "no_models"
    empty_models.mkdir()
    env = dict(os.environ)
    env["BLAZINGTABLE_MODELS"] = str(empty_models)

    dng = tmp / "nomodel.dng"
    btio.run_plain([GEN, dng, "320", "240"])

    def strict_json(text: str):
        try:
            return json.loads(text)
        except ValueError:
            return None

    rc, out, err = run([CLI, "render", dng, tmp / "nomodel.png", "--ai-mask", "subject",
                        "--overwrite", "--log-json"], timeout=180, env=env)
    doc = strict_json(out)
    check("render_missing_model_exit4",
          rc == 4 and isinstance(doc, dict) and doc.get("ok") is False,
          f"rc={rc} out={out[:200]} err={err[-200:]}")
    check("render_missing_model_code",
          isinstance(doc, dict) and "MODEL_NOT_INSTALLED" in json.dumps(doc),
          out[:200])
    check("render_missing_model_not_written", not (tmp / "nomodel.png").exists())

    # batch: every 4th job with --ane-wf4 needs the SAM 3.1 + BiRefNet weights.
    binputs = []
    for i in range(4):
        d = tmp / f"batchnm{i}.dng"
        btio.run_plain([GEN, d, "320", "240"])
        binputs.append(str(d))
    bdir = tmp / "batchnm_out"
    bdir.mkdir()
    rc, out, err = run([CLI, "batch", *binputs, str(bdir), "--parallel", "1",
                        "--ane-wf4", "--json"], timeout=300, env=env)
    doc = strict_json(out)
    check("batch_missing_model_exit4", rc == 4 and isinstance(doc, dict), f"rc={rc} {out[:200]}")
    check("batch_missing_model_strict_json",
          isinstance(doc, dict) and doc.get("photos_ok", -1) < doc.get("photos_total", 0),
          out[:200])

    rc, out, err = run([CLI, "batch", *binputs, str(bdir), "--parallel", "1",
                        "--definitely-not-a-flag"], timeout=60, env=env)
    check("batch_unknown_flag_exit2", rc == 2 and out.strip() == "", f"rc={rc} out={out[:120]}")

    # agent: strict JSON envelope from the kernel, exit 0 with a typed error.
    rc, out, err = run([CLI, "agent", "--store", str(tmp / "nm_store"), "--rpc",
                        '{"jsonrpc":"2.0","id":1,"method":"ai.prewarm","params":{"models":["ansel_raw_denoise"]}}'],
                       timeout=120, env=env)
    doc = strict_json(out)
    check("agent_prewarm_missing_model_strict_json",
          rc == 0 and isinstance(doc, dict)
          and doc.get("error", {}).get("data", {}).get("type") == "MODEL_NOT_INSTALLED"
          and "[MODEL_NOT_INSTALLED]" in doc.get("error", {}).get("message", ""),
          f"rc={rc} {out[:300]} err={err[-200:]}")
    rc, out, err = run([CLI, "agent", "--store", str(tmp / "nm_store"), "--rpc",
                        '{"jsonrpc":"2.0","id":2,"method":"ai.prewarm","params":{"models":["nope"]}}'],
                       timeout=120, env=env)
    doc = strict_json(out)
    check("agent_unknown_model_id_typed_error",
          rc == 0 and isinstance(doc, dict)
          and doc.get("error", {}).get("data", {}).get("type") == "INVALID_PARAM",
          f"rc={rc} {out[:200]}")
    rc, _, err = run([CLI, "agent", "--definitely-not-a-flag"], timeout=60, env=env)
    check("agent_unknown_flag_exit2", rc == 2, f"rc={rc}")

    # cull has no CoreML model dependency: strict JSON + exit 0 still holds.
    cull_dir = tmp / "cullnm"
    cull_dir.mkdir()
    btio.write_png8_rgb(cull_dir / "a.png", 64, 48, bytes([180, 150, 120] * (64 * 48)))
    rc, out, err = run([CLI, "cull", cull_dir, "--json"], timeout=180, env=env)
    doc = strict_json(out)
    check("cull_missing_model_env_strict_json",
          rc == 0 and isinstance(doc, dict), f"rc={rc} {err[-200:]}")
    rc, out, err = run([CLI, "cull", cull_dir, "--nope"], timeout=60, env=env)
    check("cull_unknown_flag_exit2", rc == 2, f"rc={rc}")

    # models: strict JSON report + the contract's exit code for missing weights.
    rc, out, err = run([CLI, "models", "verify", "--model", "all", "--json"], timeout=120, env=env)
    doc = strict_json(out)
    check("models_verify_missing_exit4_strict_json",
          rc == 4 and isinstance(doc, dict) and doc.get("ok") is False,
          f"rc={rc} {out[:200]} err={err[-200:]}")
    rc, out, err = run([CLI, "models", "list", "--json"], timeout=120, env=env)
    doc = strict_json(out)
    check("models_list_missing_strict_json", rc == 0 and isinstance(doc, dict), f"rc={rc}")
    rc, out, err = run([CLI, "models", "verify", "--model", "bogus", "--json"], timeout=60, env=env)
    check("models_verify_unknown_model_exit2", rc == 2, f"rc={rc}")


# ---------------------------------------------------------------------------
# 4. PNG16 iCCP + eXIf chunks (flat and noisy)
# ---------------------------------------------------------------------------
def png_chunks(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    chunks = []
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        crc = struct.unpack(">I", data[pos + 8 + ln:pos + 12 + ln])[0]
        chunks.append((tag, body, crc == (zlib.crc32(tag + body) & 0xFFFFFFFF)))
        pos += 12 + ln
        if tag == b"IEND":
            break
    return chunks


def check_png16_chunks(label: str, path: Path) -> None:
    chunks = png_chunks(path)
    tags = [c[0] for c in chunks]
    check(f"{label}_has_iccp_and_exif", b"iCCP" in tags and b"eXIf" in tags, str(tags))
    check(f"{label}_chunk_crcs_valid", all(c[2] for c in chunks))
    iccp = next((c[1] for c in chunks if c[0] == b"iCCP"), b"")
    exif = next((c[1] for c in chunks if c[0] == b"eXIf"), b"")
    # iCCP: name\0 compression-method passed zlib profile
    name, _, rest = iccp.partition(b"\x00")
    profile = b""
    if rest[:1] == b"\x00":
        try:
            profile = zlib.decompress(rest[1:])
        except zlib.error:
            profile = b""
    # ICC profile header: 4-byte size + CMM + version + class + space + PCS,
    # then the 'acsp' signature at byte offset 36.
    check(f"{label}_iccp_profile_valid",
          bool(name) and profile[36:40] == b"acsp" and len(profile) > 100,
          f"name={name[:16]} bytes={len(profile)} sig={profile[36:40]!r}")
    check(f"{label}_exif_tiff_header",
          exif[:4] in (b"II*\x00", b"MM\x00*"), f"head={exif[:4]!r}")


def test_png16_chunks(tmp: Path) -> None:
    dng = tmp / "flat.dng"
    btio.run_plain([GEN, dng, "192", "128"])
    flat_out = tmp / "flat.png"
    rc, _, err = run([CLI, "render", dng, flat_out, "--bpp", "16", "--overwrite"])
    check("flat_png16_renders", rc == 0 and flat_out.is_file(), err[-200:])
    if flat_out.is_file():
        check_png16_chunks("flat_png16", flat_out)

    # Deterministic pseudo-random noise so the export goes through the real
    # per-pixel encoded path rather than a flat run-length fast path.
    W, H = 256, 192
    state = 0x12345678
    pixels = bytearray()
    for _ in range(W * H):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        r = (state >> 16) & 0xFF
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        g = (state >> 16) & 0xFF
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        b = (state >> 16) & 0xFF
        pixels += bytes((r, g, b))
    noisy_in = tmp / "noisy.png"
    btio.write_png8_rgb(noisy_in, W, H, bytes(pixels))
    noisy_out = tmp / "noisy16.png"
    rc, _, err = run([CLI, "render", noisy_in, noisy_out, "--bpp", "16", "--overwrite"])
    check("noisy_png16_renders", rc == 0 and noisy_out.is_file(), err[-200:])
    if noisy_out.is_file():
        check_png16_chunks("noisy_png16", noisy_out)
        w, h, ch, samples = btio.png_pixels16(noisy_out)
        check("noisy_png16_is_16bit_rgb",
              w == W and h == H and ch == 3 and len(set(samples[:3000])) > 100,
              f"{w}x{h}x{ch}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bt_p16_oracles_") as td:
        tmp = Path(td)
        test_exif_rotation(tmp)
        test_forced_byte_budget(tmp)
        test_strict_json_missing_models(tmp)
        test_png16_chunks(tmp)
    print(f"P16_WAVE2_ORACLES pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
