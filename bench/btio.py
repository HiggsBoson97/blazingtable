#!/usr/bin/env python3
"""Shared, dependency-free image IO + CLI helpers for the Blazingtable suites.

Everything here is stdlib-only: PNG/TIFF readers and writers used to prove pixel
invariants without pulling in numpy/Pillow, plus the one funnel every suite uses
to invoke the single `blazingtable` binary.

There is exactly one binary (`build/blazingtable`) with subcommands, so `run_cli`
inserts the subcommand when a suite still passes the old positional form:

    run_cli([CLI, "in.dng", "out.png", "--width", "120"])   ->  blazingtable render ...
    run_cli([CLI, "--validate", "g.btgrade"])               ->  blazingtable render ...
    run_cli([CLI, "schema", "ops"])                         ->  blazingtable schema ops

`btgrade` helpers write native sidecars (`.btgrade`, JSON) — Blazingtable has no
other sidecar format.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"
GEN = BUILD / "gen_torture_dng"
APP = BUILD / "Blazingtable.app" / "Contents" / "MacOS" / "Blazingtable"

SUBCOMMANDS = {
    "render", "batch", "agent", "cull", "bench", "models", "schema", "docs",
    "list-ai-models", "version", "help", "dust-detect",  # P18 Track A
    "cache", "match",  # P19 Track A / C
}
RENDER_FLAGS = {
    "--validate", "--dump-grade-json", "--edit-json", "--write-grade",
    "--import", "--print-schema",
}

# The one source of truth for the engine version: the CMake project() literal.
# Tests compare the binary, version.h, README and the agent skill against it
# instead of pinning a release number that every bump would break.
PROJECT_VERSION_RE = re.compile(r"project\s*\(\s*blazingtable\s+VERSION\s+([0-9][0-9A-Za-z.\-]*)")


def project_version(cmake_path=None):
    """CMake `project(blazingtable VERSION x.y.z)` literal ("" when unreadable)."""
    path = Path(cmake_path) if cmake_path else ROOT / "CMakeLists.txt"
    try:
        m = PROJECT_VERSION_RE.search(path.read_text())
    except OSError:
        return ""
    return m.group(1) if m else ""


def cli_argv(cmd):
    """Normalise a command list so `cmd[0]` is a valid `blazingtable` invocation."""
    argv = [str(x) for x in cmd]
    if not argv or argv[0] != str(CLI):
        return argv
    rest = argv[1:]
    if not rest:
        return argv
    head = rest[0]
    if head in SUBCOMMANDS:
        return argv
    if head.startswith("-"):
        if head == "--list-ai-models":
            return [argv[0], "list-ai-models"] + rest[1:]
        return [argv[0], "render"] + rest
    return [argv[0], "render"] + rest


def run(cmd, timeout=120, stdin=None):
    """Run a command, returning (returncode, stdout, stderr, wall_ms)."""
    argv = cli_argv(cmd)
    t0 = time.perf_counter()
    p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, timeout=timeout, input=stdin)
    ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, ms


def run_plain(cmd, timeout=120, stdin=None):
    """Run a non-blazingtable command (sips, otool, generators, C++ tests)."""
    return subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                          timeout=timeout, input=stdin)


def run_proc(cmd, timeout=120, stdin=None):
    """Like `run_plain` but funnels a `blazingtable` invocation through the subcommand."""
    return subprocess.run(cli_argv(cmd), capture_output=True, text=True,
                          timeout=timeout, input=stdin)


def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png16_gray(path, w, h, rows_u16):
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(struct.pack(f">{w}H", *rows_u16[y]))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                           + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def write_png16_rgb(path, w, h, rows_rgb16):
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw.extend(struct.pack(f">{w * 3}H", *rows_rgb16[y]))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                           + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def write_png8_rgb(path, w, h, rows_rgb_u8):
    raw = bytearray()
    stride = w * 3
    for y in range(h):
        raw.append(0)
        raw.extend(rows_rgb_u8[y * stride:(y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                           + chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + chunk(b"IEND", b""))


def read_png16_rgb(path):
    """Pure-Python PNG reader -> (w, h, bit_depth, channels, raw_bytes)."""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Not PNG: {path}"
    pos = 8
    w = h = bd = ct = 0
    idat = bytearray()
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", body[:10])
        elif tag == b"IDAT":
            idat.extend(body)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    chans = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    bpp = chans * (bd // 8)
    stride = w * bpp
    recon = bytearray(h * stride)
    for y in range(h):
        ftype = raw[y * (stride + 1)]
        row = raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)]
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
    return w, h, bd, chans, bytes(recon)


def png_pixels16(path):
    """Decode a PNG into a flat list of 16-bit samples."""
    w, h, bd, ch, raw = read_png16_rgb(path)
    assert bd == 16, f"expected 16-bit PNG, got {bd}"
    n = w * h * ch
    return w, h, ch, list(struct.unpack(f">{n}H", raw[:n * 2]))


def png_signature(path):
    w, h, ch, samples = png_pixels16(path)
    return f"{w}x{h}x{ch}:".encode() + struct.pack(f">{len(samples)}H", *samples)


def image_stats(path):
    """(mean_luma, min, max, stddev) over a 16- or 8-bit PNG."""
    w, h, bd, ch, raw = read_png16_rgb(path)
    if bd == 16:
        n = w * h * ch
        s = struct.unpack(f">{n}H", raw[:n * 2])
        scale = 65535.0
    else:
        n = w * h * ch
        s = raw[:n]
        scale = 255.0
    luma = []
    for i in range(0, w * h):
        base = i * ch
        if ch >= 3:
            luma.append((0.2126 * s[base] + 0.7152 * s[base + 1] + 0.0722 * s[base + 2]) / scale)
        else:
            luma.append(s[base] / scale)
    mean = sum(luma) / len(luma)
    var = sum((v - mean) ** 2 for v in luma) / len(luma)
    return mean, min(luma), max(luma), var ** 0.5


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_ograde(text):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return {}


def write_edit_json(path, ops, **extra):
    """Write a declarative edit spec (`--edit-json`) around a list of ops."""
    doc = {"ops": ops}
    doc.update(extra)
    Path(path).write_text(json.dumps(doc))
    return Path(path)


def write_btgrade(path, ops, **extra):
    """Write a minimal native `.btgrade` sidecar (format/version/ops)."""
    doc = {"format": "blazingtable-grade", "version": 1, "ops": ops}
    doc.update(extra)
    Path(path).write_text(json.dumps(doc, indent=1))
    return Path(path)


def render_with_ops(input_path, out_path, ops, *args, timeout=120, grade_out=None):
    """Render `input_path` with an inline op list, returning the CLI result tuple."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"ops": ops}, f)
        spec = f.name
    cmd = [CLI, str(input_path), str(out_path), "--edit-json", spec,
           "--overwrite", "--no-grade-autoload"] + [str(a) for a in args]
    if grade_out:
        cmd += ["--write-grade", str(grade_out)]
    res = run(cmd, timeout=timeout)
    Path(spec).unlink(missing_ok=True)
    return res


def sanitise(text):
    """Strip absolute workstation paths from diagnostics before printing them."""
    return re.sub(r"(/Users|/Volumes)/\S*", "<path>", text or "")
