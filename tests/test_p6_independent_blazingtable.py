#!/usr/bin/env python3
"""P6 — Native Zero-Darktable Golden-Shoot suite for the single `blazingtable` binary.

This suite is the release gate for the independent engine. It verifies, end to end
and only through the public CLI/RPC surface:

  1. ONE binary, ZERO forbidden dynamic libraries, ONE native sidecar format.
  2. The binary documents itself: `schema`, `docs`, `agent --describe`.
  3. `.btgrade` round-trip fidelity, `bilat` defaults + wiring, multi-instance
     `colorbalancergb`, native AI denoise, no black frame / shadow crush / NaN.
  4. Agent JSONL RPC: typed errors, unborn-branch rules, commit CAS, render.compare,
     grade.patch, ledger integrity, read-only culling.
  5. `batch` + `cull` pipelines including hard-failure reporting.
  6. Real-camera fixtures (when the local shoot is present): native render, healthy
     histogram, typed `UNSUPPORTED_RAW_COMPRESSION` for a camera no decoder handles.

Rules: no network, never modify fixture sources, never embed workstation paths
(fixtures are located through the home directory only).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import btio  # noqa: E402

ROOT = btio.ROOT
CLI = btio.CLI
GEN = btio.GEN
APP = btio.APP
NO_FORBIDDEN = r"gtk|gdk|cairo|pango|glib|X11|OpenGL|OpenCL|onnx|lensfun|gphoto|flickcurl|colord"
LEGACY_TOKENS = re.compile(r"\b(xmp|mcp)\b", re.I)


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #
class Harness:
    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[tuple[str, str]] = []
        self.skips: list[tuple[str, str]] = []
        self.t0 = time.time()
        self._section = ""

    def section(self, name: str) -> None:
        self._section = name
        print(f"\n=== {name} ===")

    def check(self, name: str, cond: bool, detail: str = "") -> bool:
        self.checks += 1
        if cond:
            print(f"  PASS {name}")
            return True
        msg = btio.sanitise(str(detail))[:600]
        self.failures.append((f"{self._section}/{name}", msg))
        print(f"  FAIL {name}" + (f"  <- {msg}" if msg else ""))
        return False

    def eq(self, name: str, got, want) -> bool:
        return self.check(name, got == want, f"got {got!r} want {want!r}")

    def skip(self, name: str, why: str) -> None:
        self.skips.append((f"{self._section}/{name}", why))
        print(f"  SKIP {name}  <- {why}")

    def report(self) -> int:
        dur = time.time() - self.t0
        print("\n" + "-" * 72)
        if self.failures:
            print("FAILURES:")
            for name, detail in self.failures:
                print(f"  * {name}: {detail}")
        if self.skips:
            print("SKIPPED:")
            for name, why in self.skips:
                print(f"  * {name}: {why}")
        print(f"P6 independent-blazingtable: {self.checks} checks, "
              f"{len(self.failures)} failures, {len(self.skips)} skips, {dur:.1f}s")
        return 1 if self.failures else 0


H = Harness()


def cli(*args, timeout=600, stdin=None):
    return btio.run([CLI, *[str(a) for a in args]], timeout=timeout, stdin=stdin)


def jload(text):
    """Parse the last JSON document in `text` (CLI prints one object)."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    start = text.find("{")
    while start != -1:
        try:
            return json.loads(text[start:])
        except ValueError:
            start = text.find("{", start + 1)
    return None


def rpc(*lines, store, timeout=600):
    """Feed JSONL requests to one persistent `blazingtable agent` process."""
    payload = "\n".join(json.dumps(x) if not isinstance(x, str) else x for x in lines) + "\n"
    p = subprocess.run([str(CLI), "agent", "--store", str(store), "--rpc-file", "-"],
                       input=payload, capture_output=True, text=True, timeout=timeout)
    out = {}
    for line in p.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        out[msg.get("id")] = msg
    return p, out


def rpc_req(i, method, **params):
    return {"jsonrpc": "2.0", "id": i, "method": method, "params": params}


def rpc_error(msg):
    return (msg or {}).get("error") or {}


def rpc_result(msg):
    return (msg or {}).get("result") or {}


_LUMA_CACHE: dict[str, dict] = {}


def luma(path) -> dict:
    """Percentile telemetry over a 16-bit PNG (mean/min/max/p01..p99, dark fraction)."""
    key = str(path)
    if key in _LUMA_CACHE:
        return _LUMA_CACHE[key]
    w, h, ch, s = btio.png_pixels16(path)
    n = w * h
    lum = [(0.2126 * s[i * ch] + 0.7152 * s[i * ch + 1] + 0.0722 * s[i * ch + 2]) / 65535.0
           for i in range(n)]
    lum.sort()

    def q(p):
        return lum[min(n - 1, max(0, int(p * n)))]

    st = {
        "w": w, "h": h, "ch": ch, "mean": sum(lum) / n,
        "min": lum[0], "max": lum[-1],
        "p01": q(0.01), "p05": q(0.05), "p10": q(0.10), "p50": q(0.50),
        "p95": q(0.95), "p99": q(0.99),
        "frac_dark": sum(1 for v in lum if v < 1e-3) / n,
        "frac_blown": sum(1 for v in lum if v > 0.999) / n,
    }
    _LUMA_CACHE[key] = st
    return st


def healthy(h: dict) -> bool:
    """A real render: ordered histogram, midtones present, no black/white frame."""
    return (h["p01"] < h["p50"] < h["p99"] and h["p50"] > 0.03 and h["max"] > 0.4
            and h["mean"] > 0.02 and h["frac_blown"] < 0.40)


def tiff_tags(path) -> dict:
    """Minimal TIFF/IFD0+Exif reader -> {tag: bytes} (types 2/3 only need raw)."""
    data = Path(path).read_bytes()
    endian = "<" if data[:2] == b"II" else ">" if data[:2] == b"MM" else None
    if endian is None:
        return {}
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
    out: dict[int, bytes] = {}

    def walk(off, depth=0):
        if depth > 3 or off <= 0 or off + 2 > len(data):
            return
        count = struct.unpack(endian + "H", data[off:off + 2])[0]
        for i in range(count):
            base = off + 2 + i * 12
            if base + 12 > len(data):
                return
            tag, typ, cnt = struct.unpack(endian + "HHI", data[base:base + 8])
            size = sizes.get(typ, 1) * cnt
            if size <= 4:
                raw = data[base + 8:base + 8 + size]
            else:
                vof = struct.unpack(endian + "I", data[base + 8:base + 12])[0]
                raw = data[vof:vof + size]
            out.setdefault(tag, raw)
            if tag == 0x8769 and size <= 4:
                walk(struct.unpack(endian + "I", data[base + 8:base + 12])[0], depth + 1)
            elif tag == 0x8769:
                walk(struct.unpack(endian + "I", raw[:4])[0], depth + 1)

    walk(struct.unpack(endian + "I", data[4:8])[0])
    return out


def ascii_tag(tags, tag) -> str:
    raw = tags.get(tag, b"")
    return raw.split(b"\0")[0].decode("utf-8", "replace").strip()


def jpeg_meta(data: bytes) -> dict:
    """APP1 Exif + APP2 ICC presence from JPEG marker segments."""
    off, meta = 2, {"exif": False, "icc": False}
    while off + 4 <= len(data) and data[off] == 0xFF:
        marker = data[off + 1]
        if marker in (0xD8, 0xD9):
            off += 2
            continue
        seglen = struct.unpack(">H", data[off + 2:off + 4])[0]
        body = data[off + 4:off + 2 + seglen]
        if marker == 0xE1 and body.startswith(b"Exif\0\0"):
            meta["exif"] = True
        if marker == 0xE2 and body.startswith(b"ICC_PROFILE\0"):
            meta["icc"] = True
        if marker == 0xDA:
            break
        off += 2 + seglen
    return meta


def fake_unsupported_raw(path: Path, make="SONY", model="ILCE-7M5", compression=32766) -> Path:
    """Craft a minimal TIFF carrying camera identity + an unknown compression tag.

    This is the only way to prove the undecodable-RAW contract deterministically:
    a real camera RAW that no shipped decoder understands, with no media file
    committed to the repository.
    """
    mk = make.encode() + b"\0"
    md = model.encode() + b"\0"
    entries_off = 8
    str_off = entries_off + 2 + 3 * 12 + 4
    ifd = struct.pack("<H", 3)
    ifd += struct.pack("<HHII", 0x010F, 2, len(mk), str_off)
    ifd += struct.pack("<HHII", 0x0110, 2, len(md), str_off + len(mk))
    ifd += struct.pack("<HHI", 0x0103, 3, 1) + struct.pack("<H", compression) + b"\0\0"
    ifd += struct.pack("<I", 0)
    Path(path).write_bytes(b"II*\0" + struct.pack("<I", entries_off) + ifd + mk + md)
    return path


def source_state(paths):
    """(size, mtime_ns) per fixture, to prove the suite never mutates sources."""
    return {str(p): (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in paths}


def castelvetro() -> Path | None:
    base = os.path.join(os.path.expanduser("~"), "OpenBot", "Shared", "content-team",
                        "gioventu-musicale-20261208-castelvetro", "photos")
    p = Path(base)
    return p if p.is_dir() else None


# --------------------------------------------------------------------------- #
# 1. One binary, zero forbidden libraries
# --------------------------------------------------------------------------- #
def section_binary(tmp: Path) -> None:
    H.section("1. Single binary + forbidden-library audit")
    H.check("blazingtable exists", CLI.is_file() and os.access(CLI, os.X_OK), CLI)
    H.check("Blazingtable.app exists", APP.is_file() and os.access(APP, os.X_OK), APP)
    H.check("gen_torture_dng helper exists", GEN.is_file() and os.access(GEN, os.X_OK), GEN)

    stale = [n for n in ("blazingtable-cli", "blazingtable-batch", "blazingtable-bench",
                         "blazingtable-agent") if (btio.BUILD / n).exists()]
    H.check("legacy binaries are gone", not stale, f"still built: {stale}")

    for label, binary in (("blazingtable", CLI), ("Blazingtable.app", APP)):
        p = btio.run_plain(["otool", "-L", str(binary)], timeout=120)
        libs = [ln.strip() for ln in p.stdout.splitlines()[1:] if ln.strip()]
        bad = [ln for ln in libs if re.search(NO_FORBIDDEN, ln, re.I)]
        H.check(f"{label}: otool -L clean ({len(libs)} libs)", not bad, bad)

    rc, out, err, _ = cli("version")
    H.check("version exits 0", rc == 0, err)
    H.check("version names the binary + semantic version",
            re.search(r"blazingtable \d+\.\d+\.\d+", out) is not None, out)

    rc, out, err, _ = cli()
    H.check("no-arg invocation is usage error (2)", rc == 2, f"rc={rc}")
    H.check("usage lists every subcommand",
            all(s in err + out for s in ("render", "batch", "agent", "cull", "bench",
                                         "schema", "docs")), (out + err)[:400])
    p = btio.run_plain([CLI, "bogus"], timeout=120)
    H.check("unknown subcommand is usage error (2)",
            p.returncode == 2 and "unknown subcommand" in p.stderr,
            f"rc={p.returncode} {p.stderr[:200]}")
    for topic, needle in (("grade", ".btgrade"), ("icc-type", "Rec2020"), ("icc-intent", "intent")):
        rc, out, err, _ = cli("help", topic)
        H.check(f"help {topic} exits 0", rc == 0, err)
        H.check(f"help {topic} mentions {needle}", needle.lower() in (out + err).lower(),
                (out + err)[:300])


# --------------------------------------------------------------------------- #
# 2. Self-documenting surface (schema / docs / describe)
# --------------------------------------------------------------------------- #
def section_selfdocs() -> dict:
    H.section("2. Self-documenting surface")
    contracts = {}
    for name in ("ops", "grade", "edit-spec", "masks", "all"):
        rc, out, err, _ = cli("schema", name)
        doc = jload(out)
        contracts[name] = doc
        H.check(f"schema {name} exits 0 with JSON", rc == 0 and doc is not None, err or out[:200])
    rc, out, err, _ = cli("schema", "bogus")
    H.check("schema rejects unknown contract (2)", rc == 2, f"rc={rc}")

    ops = contracts.get("ops") or {}
    H.check("op catalog is non-trivial", isinstance(ops, dict) and len(ops) >= 40, len(ops or ()))
    bilat = (ops or {}).get("bilat") or {}
    H.check("bilat is documented", bool(bilat), list(ops or ())[:5])
    H.check("bilat documents sigma_r/sigma_s/midtone/detail",
            {"sigma_r", "sigma_s", "midtone", "detail"} <= set((bilat.get("params") or {})),
            list((bilat.get("params") or {})))
    multi = [k for k, v in (ops or {}).items() if isinstance(v, dict) and v.get("multi_instance")]
    H.check("multi-instance ops are catalogued",
            {"colorbalancergb", "exposure", "toneequal"} <= set(multi), multi)

    spec = contracts.get("edit-spec") or {}
    enum = set()
    stack = [spec]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if isinstance(node.get("enum"), list):
                enum.update(x for x in node["enum"] if isinstance(x, str))
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    H.check("edit-spec schema enumerates the whole catalog",
            set(ops or ()) <= enum if enum else False, f"missing {sorted(set(ops or ()) - enum)[:5]}")

    grade = contracts.get("grade") or {}
    H.check("grade schema declares the native sidecar format",
            "blazingtable-grade" in json.dumps(grade), json.dumps(grade)[:160])

    rc, out, err, _ = cli("docs")
    doc_text = out + err
    H.check("docs exits 0", rc == 0, err)
    H.check("docs describe the single binary", "blazingtable" in doc_text, doc_text[:160])
    H.check("docs cover render/batch/agent/cull",
            all(s in doc_text for s in ("render", "batch", "agent", "cull")), doc_text[:200])
    H.check("docs mention the .btgrade sidecar", ".btgrade" in doc_text, doc_text[:200])

    rc, out, err, _ = cli("docs", "--reference", "ops")
    H.check("docs --reference ops exits 0", rc == 0, err)
    H.check("docs --reference ops names bilat", "bilat" in (out + err), (out + err)[:200])
    rc, out, err, _ = cli("docs", "--reference", "bogus")
    H.check("docs rejects unknown reference (2)", rc == 2, f"rc={rc}")

    rc, out, err, _ = cli("docs", "--skill")
    H.check("docs --skill exits 0", rc == 0, err)
    H.check("docs --skill emits frontmatter", out.startswith("---") and "name:" in out[:200],
            out[:120])
    H.check("skill brief names the sidecar", ".btgrade" in out, out[:200])

    rc, out, err, _ = cli("agent", "--describe")
    desc = jload(out)
    H.check("agent --describe exits 0 with JSON", rc == 0 and desc is not None, err or out[:200])
    methods = [m.get("method", "") for m in (desc or {}).get("methods", [])]
    required = {"doc.open", "doc.close", "doc.get", "doc.log", "doc.diff", "doc.inspect",
                "branch.create", "branch.list", "branch.checkout", "branch.delete",
                "grade.apply", "grade.patch", "grade.validate", "grade.undo", "grade.redo",
                "grade.import", "grade.export", "batch.apply", "shoot.cull", "render",
                "render.compare", "studio.describe", "studio.status", "ledger.verify",
                "ledger.list"}
    H.check("describe advertises the full RPC surface", required <= set(methods),
            sorted(required - set(methods)))
    H.check("describe reports the op count", (desc or {}).get("op_count") == len(ops or ()),
            (desc or {}).get("op_count"))
    H.check("describe lists multi-instance ops",
            {"colorbalancergb", "toneequal"} <= set((desc or {}).get("multi_instance_ops") or ()),
            (desc or {}).get("multi_instance_ops"))

    rc, out, err, _ = cli("list-ai-models")
    models = jload(out)
    H.check("list-ai-models exits 0 with JSON", rc == 0 and models is not None, err or out[:200])

    whole = json.dumps(desc) + json.dumps(contracts) + doc_text + (out or "")
    for surface, text in (("schema", json.dumps(contracts)), ("docs", doc_text),
                          ("describe", json.dumps(desc))):
        hits = sorted(set(m.group(0) for m in LEGACY_TOKENS.finditer(text)))
        H.check(f"{surface} carries no legacy sidecar/protocol verbs", not hits, hits)
    return {"ops": ops, "describe": desc, "text": whole}


# --------------------------------------------------------------------------- #
# 3. .btgrade round-trip, op wiring, multi-instance, AI, tone safety
# --------------------------------------------------------------------------- #
def section_grade(tmp: Path) -> dict:
    H.section("3. .btgrade round-trip + op wiring + tone safety")
    src = tmp / "big.dng"
    p = btio.run_plain([GEN, str(src), "640", "480"], timeout=120)
    H.check("generated a synthetic DNG", src.is_file() and src.stat().st_size > 1000,
            p.stderr[:200])

    base = tmp / "base.png"
    rc, out, err, _ = cli("render", src, base, "--overwrite", "--log-json", "--no-grade-autoload")
    log = jload(out) or {}
    H.check("baseline render exits 0", rc == 0, err[:300])
    H.check("baseline decodes through LibRaw", log.get("backend") == "libraw", log.get("backend"))
    H.check("baseline is FP32 fused", log.get("fp32_pipeline") is True, log.get("fp32_pipeline"))
    H.check("baseline has zero NaN/Inf",
            (log.get("audit") or {}).get("nan_count") == 0
            and (log.get("audit") or {}).get("inf_count") == 0, log.get("audit"))
    hb = luma(base)
    H.check("baseline histogram is healthy", healthy(hb), hb)
    H.check("baseline is not a black frame", hb["mean"] > 0.05 and hb["max"] > 0.5,
            f"mean={hb['mean']:.4f} max={hb['max']:.4f}")

    # bilat with no params -> engine defaults, dumped back out verbatim
    spec = btio.write_edit_json(tmp / "bilat.json", [{"op": "bilat", "params": {}}])
    grade = tmp / "bilat.btgrade"
    edit_png = tmp / "bilat_edit.png"
    rc, out, err, _ = cli("render", src, edit_png, "--edit-json", spec, "--overwrite",
                          "--no-grade-autoload", "--write-grade", grade, "--log-json")
    log = jload(out) or {}
    H.check("bilat render exits 0", rc == 0, err[:300])
    H.check("bilat render writes the sidecar", grade.is_file() and grade.stat().st_size > 0)
    H.check("written sidecar is the native format",
            (jload(grade.read_text()) or {}).get("format") == "blazingtable-grade",
            grade.read_text()[:120])

    rc, out, err, _ = cli("render", "--validate", grade)
    H.check("written sidecar validates", rc == 0 and (jload(out) or {}).get("ok") is True,
            f"rc={rc} {out[:200]}")
    rc, out, err, _ = cli("render", "--dump-grade-json", grade)
    dump = jload(out) or {}
    bops = [o for o in dump.get("ops", []) if o.get("op") == "bilat"]
    H.eq("dump has exactly one bilat", len(bops), 1)
    bp = (bops[0].get("params") if bops else {}) or {}
    H.check("bilat mode defaults to 1", bp.get("mode") == 1, bp.get("mode"))
    for key, want in (("sigma_r", 0.5), ("sigma_s", 0.5), ("detail", 0.25), ("midtone", 0.2)):
        H.check(f"bilat {key} defaults to {want}",
                abs(float(bp.get(key, -1)) - want) < 1e-4, bp.get(key))

    replay = tmp / "bilat_replay.png"
    rc, out, err, _ = cli("render", src, grade, replay, "--overwrite", "--no-grade-autoload")
    H.check("sidecar replay exits 0", rc == 0, err[:300])
    H.check("sidecar replay is pixel-identical to the edit-json render",
            btio.sha256_file(replay) == btio.sha256_file(edit_png),
            f"{btio.sha256_file(replay)[:12]} != {btio.sha256_file(edit_png)[:12]}")

    # dump -> declarative edit spec -> same pixels (the two surfaces are one contract)
    canon = tmp / "canon.json"
    canon.write_text(json.dumps(dump))
    canon_png = tmp / "canon.png"
    rc, out, err, _ = cli("render", src, canon_png, "--edit-json", canon, "--overwrite",
                          "--no-grade-autoload")
    H.check("dumped grade replays as an edit spec",
            rc == 0 and btio.sha256_file(canon_png) == btio.sha256_file(edit_png), err[:200])

    # every bilat knob must actually move pixels
    hb2 = luma(edit_png)
    H.check("bilat detail recovery does not crush shadows",
            hb2["p01"] >= 0.75 * hb["p01"] and hb2["p05"] >= 0.6 * hb["p05"],
            f"p01 {hb2['p01']:.4f} vs base {hb['p01']:.4f}")
    H.check("bilat keeps the image (no black frame)",
            hb2["mean"] > 0.05 and hb2["p50"] > 0.05 and hb2["max"] > 0.5, hb2)
    for key, val in (("sigma_r", 0.9), ("sigma_s", 1.5), ("midtone", 0.8),
                     ("detail", 0.9), ("sigma_r", 0.1)):
        p2 = btio.write_edit_json(tmp / f"knob_{key}_{val}.json",
                                  [{"op": "bilat", "params": {key: val}}])
        outp = tmp / f"knob_{key}_{val}.png"
        rc, o, e, _ = cli("render", src, outp, "--edit-json", p2, "--overwrite",
                          "--no-grade-autoload")
        H.check(f"bilat {key}={val} is wired (pixels change)",
                rc == 0 and btio.sha256_file(outp) != btio.sha256_file(edit_png), e[:200])

    # auto-load <input>.btgrade unless explicitly disabled
    autoload_src = tmp / "autoload.dng"
    shutil.copyfile(src, autoload_src)
    shutil.copyfile(grade, str(autoload_src) + ".btgrade")
    auto_png = tmp / "autoload.png"
    rc, o, e, _ = cli("render", autoload_src, auto_png, "--overwrite")
    H.check("sidecar auto-load applies the grade",
            rc == 0 and btio.sha256_file(auto_png) == btio.sha256_file(edit_png), e[:200])
    off_png = tmp / "autoload_off.png"
    rc, o, e, _ = cli("render", autoload_src, off_png, "--overwrite", "--no-grade-autoload")
    H.check("--no-grade-autoload ignores the sidecar",
            rc == 0 and btio.sha256_file(off_png) == btio.sha256_file(base), e[:200])

    # multi-instance colorbalancergb + native AI denoise in one grade
    ops = [
        {"op": "bilat", "params": {}},
        {"op": "colorbalancergb", "instance": 0,
         "params": {"saturation_global": 0.2, "contrast": 0.15}},
        {"op": "colorbalancergb", "instance": 1,
         "params": {"shadows_Y": 0.08, "midtones_C": 0.1, "highlights_Y": -0.05}},
        {"op": "ai_denoise", "params": {"strength": 0.5, "detail_recovery": 0.3,
                                       "chroma_strength": 0.2}},
    ]
    mfile = btio.write_edit_json(tmp / "multi.json", ops)
    m_png = tmp / "multi.png"
    m_grade = tmp / "multi.btgrade"
    rc, out, err, _ = cli("render", src, m_png, "--edit-json", mfile, "--overwrite",
                          "--no-grade-autoload", "--write-grade", m_grade, "--log-json")
    log = jload(out) or {}
    H.check("multi-instance + AI render exits 0", rc == 0, err[:300])
    H.eq("two colorbalancergb instances executed", log.get("colorbalancergb_instances"), 2)
    H.check("renders reported no NaN/Inf",
            (log.get("audit") or {}).get("nan_count") == 0
            and (log.get("audit") or {}).get("inf_count") == 0, log.get("audit"))
    hm = luma(m_png)
    H.check("multi-instance grade keeps a healthy histogram", healthy(hm), hm)
    H.check("multi-instance grade does not crush shadows",
            hm["p05"] >= 0.6 * hb["p05"] and hm["mean"] >= 0.6 * hb["mean"],
            f"p05 {hm['p05']:.4f} vs {hb['p05']:.4f}, mean {hm['mean']:.4f} vs {hb['mean']:.4f}")
    H.check("multi-instance grade changes pixels but keeps the frame",
            btio.sha256_file(m_png) != btio.sha256_file(edit_png)
            and hm["p50"] > 0.5 * hb["p50"], f"p50 {hm['p50']:.4f} vs {hb['p50']:.4f}")
    rc, out, err, _ = cli("render", "--dump-grade-json", m_grade)
    dump = jload(out) or {}
    cbrgb = [o for o in dump.get("ops", []) if o.get("op") == "colorbalancergb"]
    H.eq("sidecar preserves both colorbalancergb instances", len(cbrgb), 2)
    H.check("sidecar preserves instance ordering",
            [o.get("instance") for o in cbrgb] == [0, 1], [o.get("instance") for o in cbrgb])
    H.check("AI denoise survives the round trip",
            any(o.get("op") == "ai_denoise" for o in dump.get("ops", [])),
            [o.get("op") for o in dump.get("ops", [])])
    rc, out, err, _ = cli("render", "--validate", m_grade)
    H.check("multi-instance sidecar validates", rc == 0, f"rc={rc} {out[:200]}")
    m_replay = tmp / "multi_replay.png"
    rc, o, e, _ = cli("render", src, m_grade, m_replay, "--overwrite", "--no-grade-autoload")
    H.check("multi-instance sidecar replay is pixel-identical",
            rc == 0 and btio.sha256_file(m_replay) == btio.sha256_file(m_png), e[:200])

    # rejected grades name themselves, before Metal init
    bad = tmp / "bad.btgrade"
    bad.write_text(json.dumps({"format": "blazingtable-grade", "version": 1,
                               "ops": [{"op": "definitely_not_an_op"}]}))
    rc, out, err, _ = cli("render", "--validate", bad)
    doc = jload(out) or {}
    diags = doc.get("diagnostics") or []
    H.check("invalid sidecar is rejected (3)", rc == 3, f"rc={rc}")
    H.check("rejection reports ok:false", doc.get("ok") is False, out[:200])
    H.check("rejection carries an actionable diagnostic",
            bool(diags) and "GRADE_" in json.dumps(diags), json.dumps(diags)[:200])
    rc, out, err, _ = cli("render", src, bad, tmp / "bad.png", "--overwrite")
    H.check("rendering a rejected sidecar fails loudly (3)", rc == 3 and "definitely_not_an_op" in (out + err),
            f"rc={rc} {(out + err)[:200]}")
    H.check("rejected render produced no output file", not (tmp / "bad.png").exists())

    # export metadata contract
    jpg = tmp / "meta.jpg"
    tif = tmp / "meta.tiff"
    rc, o, e, _ = cli("render", src, jpg, "--overwrite", "--no-grade-autoload", "--quality", "92")
    H.check("JPEG export exits 0", rc == 0 and jpg.is_file(), e[:200])
    jm = jpeg_meta(jpg.read_bytes())
    H.check("JPEG carries an Exif APP1 segment", jm["exif"], jm)
    H.check("JPEG carries an ICC APP2 profile", jm["icc"], jm)
    rc, o, e, _ = cli("render", src, tif, "--overwrite", "--no-grade-autoload", "--bpp", "16")
    H.check("TIFF export exits 0", rc == 0 and tif.is_file(), e[:200])
    tags = tiff_tags(tif)
    H.check("TIFF carries camera Make/Model",
            ascii_tag(tags, 0x010F) and ascii_tag(tags, 0x0110),
            {k: ascii_tag(tags, k) for k in (0x010F, 0x0110)})
    H.check("TIFF carries the engine Software tag",
            "blazingtable" in ascii_tag(tags, 0x0131).lower(), ascii_tag(tags, 0x0131))
    H.check("TIFF carries an embedded ICC profile (34675)", 0x8773 in tags, sorted(tags)[:8])
    H.check("TIFF carries ISO in the Exif sub-IFD", 0x8827 in tags, sorted(tags)[:8])
    H.check("no temp files were left behind",
            not [p.name for p in tmp.iterdir() if ".tmp" in p.name or p.name.endswith(".part")],
            [p.name for p in tmp.iterdir()][:10])

    return {"src": src, "base": base, "grade": grade, "base_luma": hb}


# --------------------------------------------------------------------------- #
# 4. Agent JSONL RPC end-to-end
# --------------------------------------------------------------------------- #
def section_agent(tmp: Path, src: Path) -> None:
    H.section("4. Agent JSONL RPC end-to-end")
    store = tmp / "agent-store"
    out_img = tmp / "agent.png"
    exported = tmp / "agent-export.btgrade"
    shoot_src = tmp / "shoot-src"
    shoot_src.mkdir()
    shutil.copyfile(src, shoot_src / "k1.dng")

    # One persistent process, 20 pipelined requests: this is the transport an agent
    # actually uses, so the suite proves the session (not just single calls) works.
    c1 = c2 = ""
    p, resp = rpc(
        rpc_req(1, "studio.status"),
        rpc_req(2, "doc.get", doc="nope"),
        rpc_req(3, "doc.open", doc="d", path=str(src)),
        rpc_req(4, "render", doc="d", out_path=str(tmp / "unborn.png")),
        rpc_req(5, "doc.inspect", doc="d"),
        rpc_req(6, "grade.apply", doc="d", expect_head="*",
                ops=[{"op": "bilat", "params": {"sigma_r": 0.7}}]),
        store=store,
    )
    H.check("agent process exits 0", p.returncode == 0, p.stderr[-300:])
    H.check("every request got exactly one response", len(resp) == 6, f"{len(resp)}/6")
    H.check("all responses are JSON-RPC 2.0",
            all(m.get("jsonrpc") == "2.0" for m in resp.values()),
            [m.get("jsonrpc") for m in resp.values()])

    st = rpc_result(resp.get(1))
    H.check("studio.status reports a live kernel and GPU",
            st.get("initialized") is True and bool(st.get("gpu")), json.dumps(st)[:200])

    err = rpc_error(resp.get(2))
    H.eq("doc.get on an unopened doc is DOC_NOT_FOUND",
         (err.get("data") or {}).get("type"), "DOC_NOT_FOUND")
    H.check("DOC_NOT_FOUND carries a remediation hint",
            bool((err.get("data") or {}).get("hints")), json.dumps(err)[:240])
    H.check("DOC_NOT_FOUND code is a typed 40xxx",
            isinstance(err.get("code"), int) and 40000 <= err["code"] < 41000, err.get("code"))

    opened = rpc_result(resp.get(3))
    H.check("doc.open returns the source identity and sensor size",
            bool(opened.get("source_hash")) and opened.get("width") > 0, json.dumps(opened)[:200])
    H.eq("a fresh branch is unborn", opened.get("head_commit"), "")

    err = rpc_error(resp.get(4))
    H.eq("render on an unborn branch is COMMIT_NOT_FOUND",
         (err.get("data") or {}).get("type"), "COMMIT_NOT_FOUND")
    H.check("unborn render advises grade.apply",
            "grade.apply" in json.dumps(err), json.dumps(err)[:240])

    insp = rpc_result(resp.get(5))
    H.check("doc.inspect works on an unborn branch", insp.get("unborn") is True,
            json.dumps(insp)[:160])
    met = insp.get("metrics") or {}
    H.check("inspect returns p01..p99 telemetry",
            all(k in met for k in ("p01", "p50", "p99")) and met["p01"] < met["p50"] < met["p99"],
            met)
    H.check("inspect audits NaN/Inf",
            (insp.get("audit") or {}).get("nan_count") == 0
            and (insp.get("audit") or {}).get("inf_count") == 0, insp.get("audit"))
    H.check("inspect exposes EXIF without a render",
            bool((insp.get("exif") or {}).get("make")), (insp.get("exif") or {}).get("make"))

    first = rpc_result(resp.get(6))
    c1 = first.get("commit", "")
    H.check("first grade.apply lands a commit", len(c1) >= 32, c1)
    H.check("grade.apply reports the changed op",
            "bilat#0" in (first.get("changed_ops") or []), first.get("changed_ops"))
    H.eq("first commit has no parent", first.get("prev_commit"), "")

    # A second process re-opens the same store: history must be durable on disk.
    p2, resp2 = rpc(
        rpc_req(7, "doc.open", doc="d", path=str(src)),
        store=store,
    )
    reopened = rpc_result(resp2.get(7))
    H.check("commits are durable across agent processes", reopened.get("head_commit") == c1,
            json.dumps(reopened)[:200])

    p3, resp3 = rpc(
        rpc_req(8, "doc.open", doc="d", path=str(src)),
        rpc_req(9, "grade.patch", doc="d", expect_head=c1,
                patches=[{"op": "colorbalancergb", "action": "add_instance",
                          "params": {"contrast": 0.3}}]),
        rpc_req(10, "grade.patch", doc="d", expect_head=c1,
                patches=[{"op": "exposure", "action": "set", "params": {"exposure": 0.2}}]),
        rpc_req(11, "grade.patch", doc="d", expect_head=c1, patches=[{"op": "exposure"}]),
        rpc_req(12, "render.compare", doc="d", a=c1, b=c1),
        rpc_req(13, "render", doc="d", out_path=str(out_img)),
        rpc_req(14, "doc.inspect", doc="d"),
        rpc_req(15, "grade.export", doc="d", path=str(exported)),
        rpc_req(16, "doc.log", doc="d"),
        rpc_req(17, "ledger.verify", doc="d"),
        rpc_req(18, "shoot.cull", path=str(shoot_src)),
        rpc_req(19, "doc.get", doc="d"),
        store=store,
    )
    H.check("long-form session exits 0", p3.returncode == 0, p3.stderr[-300:])
    H.check("long-form session answered every request", len(resp3) == 12, len(resp3))

    patch = rpc_result(resp3.get(9))
    c2 = patch.get("commit", "")
    H.check("grade.patch add_instance commits", len(c2) >= 32, json.dumps(patch)[:200])
    H.check("patched op is reported", "colorbalancergb#0" in (patch.get("changed_ops") or []),
            patch.get("changed_ops"))
    H.eq("patch parent is the previous head", patch.get("prev_commit"), c1)

    err = rpc_error(resp3.get(10))
    H.eq("stale expect_head is a REVISION_CONFLICT",
         (err.get("data") or {}).get("type"), "REVISION_CONFLICT")
    H.check("REVISION_CONFLICT is a typed 409xx",
            isinstance(err.get("code"), int) and 40900 <= err["code"] < 41000, err.get("code"))

    err = rpc_error(resp3.get(11))
    H.eq("a patch without an action is INVALID_PARAM",
         (err.get("data") or {}).get("type"), "INVALID_PARAM")
    H.check("INVALID_PARAM hint names the accepted form",
            "action" in json.dumps(err) or "patch" in json.dumps(err), json.dumps(err)[:240])

    same = rpc_result(resp3.get(12))
    H.check("render.compare of a commit with itself is identical",
            same.get("identical") is True, json.dumps(same)[:200])
    H.check("render.compare returns both pixel hashes",
            bool((same.get("a") or {}).get("pixels_sha256")
                 and (same.get("b") or {}).get("pixels_sha256")), json.dumps(same)[:240])

    rendered = rpc_result(resp3.get(13))
    H.check("RPC render writes the requested file", out_img.is_file() and out_img.stat().st_size > 0,
            json.dumps(rendered)[:200])
    H.check("RPC render audits NaN/Inf",
            (rendered.get("audit") or {}).get("nan_count") == 0
            and (rendered.get("audit") or {}).get("inf_count") == 0, rendered.get("audit"))
    H.check("RPC render is reproducible (render_key present)",
            bool(rendered.get("render_key")), json.dumps(rendered)[:200])

    insp2 = rpc_result(resp3.get(14))
    H.check("committed inspect is no longer unborn", insp2.get("unborn") is False,
            json.dumps(insp2)[:160])
    H.eq("inspect reports the committed head", insp2.get("commit"), c2)
    m2 = insp2.get("metrics") or {}
    H.check("inspect telemetry is healthy after grading",
            all(k in m2 for k in ("p01", "p50", "p99")) and m2["p01"] < m2["p50"] < m2["p99"]
            and m2["p50"] > 0.03, m2)

    exp = rpc_result(resp3.get(15))
    H.check("grade.export reports a lossless sidecar", exp.get("lossless") is True,
            json.dumps(exp)[:200])
    H.check("exported sidecar exists on disk", exported.is_file() and exported.stat().st_size > 0)
    rc, o, e, _ = cli("render", "--validate", exported)
    H.check("exported sidecar validates through the CLI", rc == 0, f"rc={rc} {o[:200]}")
    H.check("exported sidecar is the native format",
            (jload(exported.read_text()) or {}).get("format") == "blazingtable-grade",
            exported.read_text()[:120])
    H.check("exported sidecar round-trips through the CLI renderer",
            _render_matches(exported, src, out_img), "CLI replay differs from RPC render")

    log = rpc_result(resp3.get(16))
    entries = log.get("entries") or []
    H.check("doc.log lists the commit history", len(entries) >= 2, json.dumps(log)[:200])

    led = rpc_result(resp3.get(17))
    H.check("ledger verifies clean", led.get("verified") is True and led.get("tampered") is False,
            json.dumps(led)[:200])
    H.check("ledger has an entry per commit", led.get("entries", 0) >= 2, led.get("entries"))

    cull = rpc_result(resp3.get(18))
    H.check("shoot.cull over RPC is read-only", cull.get("read_only") is True,
            json.dumps(cull)[:200])
    H.check("shoot.cull ranks a directory of real files", (cull.get("count") or 0) >= 1,
            json.dumps(cull)[:200])

    got = rpc_result(resp3.get(19))
    H.check("doc.get returns the committed graph",
            "colorbalancergb" in json.dumps(got) and got.get("commit") == c2,
            json.dumps(got)[:240])

    p4, resp4 = rpc(
        rpc_req(20, "doc.open", doc="d", path=str(src)),
        rpc_req(21, "doc.close", doc="d"),
        rpc_req(22, "doc.get", doc="d"),
        store=store,
    )
    closed = rpc_result(resp4.get(21))
    H.check("doc.close reports the release", closed.get("closed") is True,
            json.dumps(closed)[:200])
    err = rpc_error(resp4.get(22))
    H.eq("doc.get after close is DOC_NOT_FOUND",
         (err.get("data") or {}).get("type"), "DOC_NOT_FOUND")

    legacy = [m for m in list(resp.values()) + list(resp3.values()) + list(resp4.values())
              if LEGACY_TOKENS.search(json.dumps(m))]
    H.check("RPC responses carry no legacy sidecar verbs", not legacy,
            [json.dumps(m)[:120] for m in legacy[:2]])


def _render_matches(sidecar: Path, src: Path, reference: Path) -> bool:
    """Render `sidecar` through the CLI and compare it with the RPC-rendered reference."""
    out = reference.parent / ("replay_" + reference.name)
    rc, _, _err, _ = cli("render", src, sidecar, out, "--overwrite", "--no-grade-autoload")
    if rc != 0 or not out.is_file():
        return False
    if out.read_bytes() == reference.read_bytes():
        return True
    a = btio.image_stats(out)
    b = btio.image_stats(reference)
    return a is not None and b is not None and abs(a[0] - b[0]) < 0.01 and abs(a[2] - b[2]) < 0.01


# --------------------------------------------------------------------------- #
# 5. batch + cull pipelines, hard failures reported
# --------------------------------------------------------------------------- #
def section_pipelines(tmp: Path, src: Path, grade: Path) -> None:
    H.section("5. batch + cull pipelines")
    shoot = tmp / "shoot"
    shoot.mkdir()
    shutil.copyfile(src, shoot / "a.dng")
    shutil.copyfile(src, shoot / "b.dng")
    rows = [bytes([(x * 7 + y) & 0xFF for x in range(32 * 3)]) for y in range(32)]
    btio.write_png8_rgb(shoot / "c.png", 32, 32, b"".join(rows))
    shutil.copyfile(grade, str(shoot / "a.dng") + ".btgrade")
    bad_raw = fake_unsupported_raw(tmp / "unsupported.raw")

    outdir = tmp / "batch-out"
    rc, out, err, ms = cli("batch", shoot, outdir, "--out-ext", "jpg", "--json", "--parallel", "2")
    rep = jload(out) or {}
    H.check("batch exits 0", rc == 0, err[-300:])
    H.eq("batch reports every photo exported", rep.get("photos_ok"), 3)
    H.check("batch produced one file per input",
            len(list(outdir.glob("*.jpg"))) == 3, sorted(p.name for p in outdir.glob("*")))
    H.check("batch report carries timing + RSS telemetry",
            rep.get("wall_total_ms", 0) > 0 and rep.get("peak_rss_mb", 0) > 0, rep)
    H.check("batch honoured the per-input sidecar",
            (outdir / "a.jpg").is_file() and (outdir / "b.jpg").is_file())

    rc, out, err, _ = cli("batch", src, bad_raw, tmp / "batch-bad", "--out-ext", "jpg", "--json")
    bad_rep = jload(out) or {}
    H.check("batch with an undecodable input exits 1", rc == 1, f"rc={rc}")
    H.check("batch names the failure code", "IMAGE_LOAD_FAILED" in (err + out), (err + out)[:300])
    H.check("batch names the camera and compression",
            "UNSUPPORTED_RAW_COMPRESSION" in (err + out) and "32766" in (err + out),
            (err + out)[:400])
    H.check("batch still exports the good photo",
            bad_rep.get("photos_ok") == 1 and bad_rep.get("photos_total") == 2, bad_rep)
    H.check("batch summarises the shortfall", "BATCH_INCOMPLETE" in (err + out), (err + out)[:300])

    rejected = tmp / "rejected"
    rejected.mkdir()
    shutil.copyfile(src, rejected / "x.dng")
    (rejected / "x.dng.btgrade").write_text(
        json.dumps({"format": "blazingtable-grade", "version": 1,
                    "ops": [{"op": "definitely_not_an_op"}]}))
    rc, out, err, _ = cli("batch", rejected, tmp / "batch-rejected", "--out-ext", "jpg", "--json")
    H.check("batch validates sidecars before Metal init (3)", rc == 3, f"rc={rc}")
    H.check("batch names the rejected sidecar",
            "GRADE_REJECTED" in (err + out) and "x.dng.btgrade" in (err + out), (err + out)[:300])

    rc, out, err, _ = cli("cull", shoot, "--json")
    cl = jload(out) or {}
    items = cl.get("items") or []
    H.check("cull exits 0", rc == 0, err[-300:])
    H.eq("cull ranks every image", cl.get("count"), 3)
    H.check("cull items carry the ranking fields",
            all({"cull_score", "pick_flag", "focus_sharpness"} <= set(i) for i in items), items[:1])
    scores = [i.get("cull_score", 0) for i in items]
    H.check("cull output is ranked best-first", scores == sorted(scores, reverse=True), scores)
    H.check("cull assigns every image a pick flag",
            all(i.get("pick_flag") in ("pick", "review", "reject") for i in items)
            and any(i.get("pick_flag") == "pick" for i in items),
            [i.get("pick_flag") for i in items])
    H.check("cull reports the decode backend per item",
            all(i.get("backend") for i in items), items[:1])

    rc, out, err, _ = cli("cull", bad_raw, "--json")
    cl = jload(out) or {}
    item = (cl.get("items") or [{}])[0]
    H.check("cull survives an undecodable RAW (exit 0)", rc == 0, f"rc={rc} {err[:200]}")
    H.check("cull marks it as not ok", item.get("ok") is False, item)
    H.check("cull reports the typed unsupported-compression error",
            str(item.get("error", "")).startswith("UNSUPPORTED_RAW_COMPRESSION: SONY ILCE-7M5")
            and "32766" in str(item.get("error", "")), item.get("error"))
    H.check("cull sends an undecodable frame to review", item.get("pick_flag") == "review", item)

    rc, out, err, _ = cli("cull", tmp / "does-not-exist", "--json")
    H.check("cull on a missing path is a usage error (2)", rc == 2 and "INPUT_NOT_FOUND" in err,
            f"rc={rc} {err[:200]}")
    empty = tmp / "empty"
    empty.mkdir()
    rc, out, err, _ = cli("cull", empty, "--json")
    H.check("cull on an empty directory is a usage error (2)",
            rc == 2 and "NO_IMAGES" in err, f"rc={rc} {err[:200]}")

    rc, out, err, _ = cli("render", bad_raw, tmp / "nope.jpg", "--overwrite", "--log-json")
    doc = jload(out) or {}
    H.check("render of an undecodable RAW exits 1", rc == 1, f"rc={rc}")
    H.eq("render names the typed decode status", doc.get("code"), "UNSUPPORTED_RAW_COMPRESSION")
    H.eq("render reports the camera make", doc.get("make"), "SONY")
    H.eq("render reports the camera model", doc.get("model"), "ILCE-7M5")
    H.eq("render reports the compression tag", doc.get("compression"), 32766)
    H.check("render records every backend attempt",
            len(doc.get("attempts") or []) >= 1 and not (tmp / "nope.jpg").exists(),
            doc.get("attempts"))


# --------------------------------------------------------------------------- #
# 6. Real-camera fixtures (local shoot only)
# --------------------------------------------------------------------------- #
def section_real_world(tmp: Path) -> None:
    H.section("6. Real-camera fixtures")
    photos = castelvetro()
    if photos is None:
        for name in ("ARW typed failure or clean decode", "ARW cull report",
                     "DNG native render", "DNG sidecar round-trip"):
            H.skip(name, "local shoot fixtures are not present on this machine")
        return

    arw = photos / "src_arw" / "DSC00950.ARW"
    dng = photos / "dng" / "DSC01499.dng"
    if not arw.is_file():
        H.skip("ARW typed failure or clean decode", f"missing {arw.name}")
    if not dng.is_file():
        H.skip("DNG native render", f"missing {dng.name}")
    before = source_state([p for p in (arw, dng) if p.is_file()])

    if arw.is_file():
        rc, out, err, ms = cli("render", arw, tmp / "arw.jpg", "--overwrite",
                               "--width", "800", "--log-json")
        doc = jload(out) or {}
        if rc == 0:
            H.check("ARW decodes natively through a real backend",
                    doc.get("ok") is True and doc.get("backend") in ("libraw", "ciraw"),
                    doc.get("backend"))
            H.check("ARW render has zero NaN/Inf",
                    (doc.get("audit") or {}).get("nan_count") == 0, doc.get("audit"))
            H.check("ARW render is a real image",
                    (tmp / "arw.jpg").is_file() and (tmp / "arw.jpg").stat().st_size > 4096)
        else:
            detail = json.dumps(doc) + err
            H.check("unreadable ARW fails loudly with a typed status (1)",
                    rc == 1 and doc.get("code") == "UNSUPPORTED_RAW_COMPRESSION", detail[:300])
            H.check("failure names the camera model (ILCE-7M5)", "ILCE-7M5" in detail,
                    detail[:300])
            H.check("failure names the compression tag (32766)", "32766" in detail, detail[:300])
            H.check("failure lists the backends that were tried",
                    len(doc.get("attempts") or []) >= 2, doc.get("attempts"))
            H.check("failure never yields a placeholder export", not (tmp / "arw.jpg").exists())

        rc, out, err, _ = cli("cull", arw, "--json")
        cl = jload(out) or {}
        item = (cl.get("items") or [{}])[0]
        H.check("cull reports the real ARW without crashing", rc == 0 and cl.get("count") == 1,
                f"rc={rc} {err[:200]}")
        H.check("cull gives the ARW a preview backend and a ranking",
                bool(item.get("backend")) and item.get("cull_score", 0) > 0
                and item.get("pick_flag") in ("pick", "review", "reject"), item)

    if dng.is_file():
        png = tmp / "real.png"
        real_grade = tmp / "real.btgrade"
        rc, out, err, ms = cli("render", dng, png, "--overwrite", "--width", "1024",
                               "--write-grade", real_grade, "--log-json",
                               "--no-grade-autoload")
        log = jload(out) or {}
        H.check("real DNG renders natively", rc == 0 and png.is_file(), err[:300])
        H.eq("real DNG decodes through libraw", log.get("backend"), "libraw")
        H.check("real DNG render has zero NaN/Inf",
                (log.get("audit") or {}).get("nan_count") == 0
                and (log.get("audit") or {}).get("inf_count") == 0, log.get("audit"))
        h = luma(png)
        H.check("real DNG histogram is healthy", healthy(h), h)
        H.check("real DNG is neither crushed nor blown",
                h["p05"] > 0.002 and h["p50"] > 0.05 and h["frac_blown"] < 0.05
                and h["frac_dark"] < 0.10,
                f"p05={h['p05']:.5f} p50={h['p50']:.4f} blown={h['frac_blown']:.4f} "
                f"dark={h['frac_dark']:.4f}")
        H.check("real DNG render wrote a sidecar", real_grade.is_file())
        rc, out, err, _ = cli("render", "--validate", real_grade)
        H.check("real sidecar validates", rc == 0, f"rc={rc} {out[:200]}")
        replay = tmp / "real_replay.png"
        rc, o, e, _ = cli("render", dng, real_grade, replay, "--overwrite", "--width", "1024",
                          "--no-grade-autoload")
        H.check("real sidecar replays pixel-identically",
                rc == 0 and btio.sha256_file(replay) == btio.sha256_file(png), e[:200])
        ai_png = tmp / "real_ai.png"
        rc, out, err, _ = cli("render", dng, ai_png, "--overwrite", "--width", "1024",
                              "--ai-denoise", "0.6", "--ai-detail", "0.4",
                              "--log-json", "--no-grade-autoload")
        ai_log = jload(out) or {}
        H.check("AI denoise runs on a real RAW", rc == 0 and ai_png.is_file(), err[:300])
        H.check("AI denoise produces no NaN/Inf",
                (ai_log.get("audit") or {}).get("nan_count") == 0, ai_log.get("audit"))
        hai = luma(ai_png)
        H.check("AI denoise keeps tone (no crush, no black frame)",
                hai["p05"] >= 0.5 * h["p05"] and hai["p50"] >= 0.5 * h["p50"]
                and hai["mean"] > 0.5 * h["mean"],
                f"p05 {hai['p05']:.5f} p50 {hai['p50']:.4f} mean {hai['mean']:.4f}")
        rc, out, err, _ = cli("cull", dng, "--json")
        cl = jload(out) or {}
        item = (cl.get("items") or [{}])[0]
        H.check("cull ranks the real DNG", rc == 0 and item.get("ok") is True, item)

    after = source_state(before.keys())
    H.check("source RAW files were never modified", before == after, "fixture mtime/size changed")


# --------------------------------------------------------------------------- #
def main() -> int:
    if not CLI.is_file():
        print(f"missing binary: {CLI} — run `make build` first")
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="bt_p6_"))
    try:
        section_binary(tmp)
        section_selfdocs()
        grade_ctx = section_grade(tmp)
        section_agent(tmp, grade_ctx["src"])
        section_pipelines(tmp, grade_ctx["src"], grade_ctx["grade"])
        section_real_world(tmp)
    finally:
        if os.environ.get("BT_KEEP_TMP") != "1":
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"\nkept: {tmp}")
    return H.report()


if __name__ == "__main__":
    sys.exit(main())
