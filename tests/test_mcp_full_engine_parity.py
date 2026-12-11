#!/usr/bin/env python3
"""Stage 4 — MCP <-> full engine parity harness.

This is the Step-0 gate for deleting every remaining hardcoded op whitelist in
`src/studio/`: it proves, before and after the refactor, that the Studio MCP
surface and the central engine are ONE single source of truth.

Section 1 — 100% schema parity (no GPU):
    * `blazingtable-cli --print-schema` (`x-blazingtable-ops`) and
      `blazingtable-studio --describe` (`ops`) describe the same op catalog.
    * 0 missing ops, 0 extra ops, 0 missing params, 0 extra params, and every
      param keeps identical type / count / enum / alias / optional / effect.
    * `mask`, `multi_instance` flags agree per op.
    * the `mask` schema covers drawn shapes, parametric channels, raster
      references and native Apple Silicon AI masks.
    * the four Apple Silicon AI ops exist on both sides.

Section 2 — behavioural op coverage (GPU, one graph):
    * a graph containing EVERY engine op validates, lowers to a PipeState and is
      100% .xmp-lossless — i.e. no op is "known" to one surface but rejected by
      another.

Section 3 — end-to-end render / .xmp round-trip matrix (GPU):
    geometry+optics, denoise+detail, colour+tone, masks (drawn / parametric /
    raster / AI), Apple Silicon AI ops, multi-instance ops and `studio_note`
    lossy-export refusal, each through `grade.validate`, `grade.apply`,
    `render` (audit.nan_count == 0, audit.inf_count == 0), `xmp.export`,
    `xmp.import`, `render.compare` and `ledger.verify`.

Section 4 — packed layouts and the doc.close lifecycle:
    toneequal v2 (72 B) / diffuse (60 B) offsets, `doc.close` releasing the
    decoded source and a reopen re-decoding it.

Section 5 — MCP tool surface and agent verbs (GPU):
    * <= 30 tools, every advertised tool answers on the line-delimited RPC
      transport, every `required` field is enforced.
    * `grade.apply` (full graph replacement) vs `grade.patch` (incremental
      add_instance/remove/enable/disable/set edits), `expect_head` CAS and AI
      Edit Ledger provenance per commit.
    * `doc.close` + decoded-source LRU under `--max-cached-sources` /
      `--cache-mb`, with transparent re-decode after an eviction.
    * `shoot.cull`, `doc.inspect` + `render(include_metrics)`, `style.apply`
      (CAS + ledger) and `batch.apply` (including its out_dir write guard).

Section 6 — pilot regressions B1-B7:
    B1 toneequal v2 72-byte layout + guided-filter defaults (and a loud
       diagnostic instead of a silent default when a params blob is undecodable)
    B2 diffuse 60-byte layout + a full agx parameter round-trip
    B3 parametric-only mask blobs (`blendif == 0`) never trip
       EMPTY_PARAMETRIC_MASK
    B4 multi-instance toneequal + denoiseprofile + opaque pass-through rows,
       with a loud (never silent) lossy refusal for unsupported instances
    B5 EXIF/ICC embedding across PNG/JPEG plus real ROI cropping
    B6 bounded decoded-source cache / metal footprint under eviction pressure
    B7 opaque `spots` rows render, warn, and survive the .xmp byte-for-byte

Section 7 — 100-RAW bounded-memory stress (read-only corpus):
    >= 20 real RAWs held open under `--max-cached-sources 4` (bounded
    `cached_sources` / `cache_bytes` / `metal_allocated_bytes`, evictions > 0,
    identical pixels after eviction), an unbounded A/B run, `--cache-mb`
    byte-budget eviction, `shoot.cull` over the full 100-RAW directory, and a
    zero-mutation (listing + mtime) assertion on the corpus.

Sources are read from `bench/corpus/sony-a7ii-random-100` when present and are
never written to; otherwise a synthetic torture DNG is generated in the
temporary directory. Nothing is ever written inside `bench/corpus/`.
"""
import hashlib
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import struct
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "build"
STUDIO = B / "blazingtable-studio"
CLI = B / "blazingtable-cli"
GEN = B / "gen_torture_dng"
# The corpus is often not inside the worktree (it is gitignored and large), so
# only relative candidates are probed: the worktree, then its sibling checkout.
CORPUS_CANDIDATES = (
    ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
    ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100",
)
CORPUS = next((p for p in CORPUS_CANDIDATES if p.is_dir()), CORPUS_CANDIDATES[0])
DT_NS = "{http://darktable.sf.net/}"
RAW_EXT = {".arw", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef", ".srw", ".tif", ".tiff"}

AI_OPS = ["ai_raw_denoise", "ai_denoise", "ai_mask", "ai_upscale"]

fail = []
skips = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fail.append((name, detail))


def skip(name, why):
    print("SKIP", name, why)
    skips.append((name, why))


def run(cmd, timeout=600, stdin=None):
    return subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                          timeout=timeout, input=stdin)


def studio_rpc(store, reqs, timeout=900, extra=()):
    body = "\n".join(json.dumps(r) for r in reqs)
    r = run([STUDIO, "--store", store, *[str(x) for x in extra], "--rpc-file", "-"],
            timeout=timeout, stdin=body)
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


def err_type(resp):
    e = resp.get("error") if isinstance(resp, dict) else None
    if not e:
        return ""
    return (e.get("data") or {}).get("type", "")


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def corpus_listing(directory=None):
    """Snapshot of bench/corpus so the run can prove it wrote nothing there."""
    root = Path(directory or CORPUS)
    out = {}
    if not root.is_dir():
        return out
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


def framing_ok(name, out, reqs):
    """Every request line must yield exactly one parsable response line."""
    bad = [o for o in out if "raw" in o]
    check(name, len(out) == len(reqs) and not bad,
          f"{len(out)}/{len(reqs)} lines, unparsable={str(bad)[:160]}")


# ---- darktable binary blob helpers (the layouts B1-B4 assert on) -----------
def dt_blob(raw):
    """Encode bytes the way darktable writes xmp/dtstyle params: gz<NN> + base64(zlib)."""
    comp = zlib.compress(bytes(raw), 6)
    factor = max(2, min(99, (len(raw) + len(comp) - 1) // max(1, len(comp)) + 1))
    return "gz%02d" % factor + base64.b64encode(comp).decode()


def dt_unblob(value):
    if not value:
        return b""
    if value.startswith("gz"):
        return zlib.decompress(base64.b64decode(value[4:]))
    return bytes.fromhex(value)


def gzip_wrapped(raw):
    """A gzip stream, i.e. what darktable never writes: the reader must reject it
    loudly instead of silently substituting defaults."""
    c = zlib.compressobj(9, zlib.DEFLATED, 31)
    return c.compress(bytes(raw)) + c.flush()


def png_dims(path):
    """(width, height) straight from the PNG IHDR: no pixel decoding needed."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return (0, 0)
    return struct.unpack(">II", data[16:24])


def bmp_peak_8bit(png_path, tmp_dir):
    """Peak byte of a PNG rasterised to 8-bit BMP via CoreGraphics (`sips`).

    A canonical 0..1 matte peaks at 255; a matte with the 0.85 render opacity
    baked in peaks at ~217, so this distinguishes the two without a PNG decoder.
    """
    bmp = Path(tmp_dir) / (Path(png_path).stem + "_peak.bmp")
    r = subprocess.run(["sips", "-s", "format", "bmp", str(png_path), "--out", str(bmp)],
                       capture_output=True)
    if r.returncode != 0 or not bmp.exists():
        return -1
    data = bmp.read_bytes()
    if data[:2] != b"BM":
        return -1
    off = struct.unpack_from("<I", data, 10)[0]
    return max(data[off:]) if len(data) > off else -1


def xmp_rows(path):
    """{(operation, instance): decoded params/blendop bytes + metadata} of an .xmp."""
    rows = {}
    for node in ET.parse(path).iter():
        op = node.get(DT_NS + "operation")
        if not op:
            continue
        inst = int(node.get(DT_NS + "multi_priority") or 0)
        blend = node.get(DT_NS + "blendop_params")
        rows[(op, inst)] = {
            "params": dt_unblob(node.get(DT_NS + "params") or ""),
            "blendop": dt_unblob(blend) if blend else None,
            "blendop_version": int(node.get(DT_NS + "blendop_version") or 0),
            "modversion": int(node.get(DT_NS + "modversion") or 0),
            "enabled": node.get(DT_NS + "enabled") == "1",
            "multi_name": node.get(DT_NS + "multi_name") or "",
        }
    return rows


def write_xmp(path, rows, history_end=None, iop_order_version=4):
    """Write a minimal darktable 5.x sidecar from decoded rows (fixture builder)."""
    hist = []
    for num, r in enumerate(rows):
        params = r["params"]
        params = dt_blob(params) if isinstance(params, (bytes, bytearray)) else (params or "")
        blend = r.get("blendop")
        blend = dt_blob(blend) if isinstance(blend, (bytes, bytearray)) else (blend or "")
        li = [f'<rdf:li darktable:num="{num}"',
              f'darktable:operation="{r["op"]}"',
              f'darktable:enabled="{1 if r.get("enabled", True) else 0}"',
              f'darktable:modversion="{r.get("modversion", 1)}"',
              f'darktable:params="{params}"',
              f'darktable:multi_name="{r.get("multi_name", "")}"',
              f'darktable:multi_priority="{r.get("inst", 0)}"']
        if blend:
            li.append(f'darktable:blendop_version="{r.get("blendop_version", 14)}"')
            li.append(f'darktable:blendop_params="{blend}"')
        hist.append("     " + " ".join(li) + "/>")
    end = history_end if history_end is not None else len(rows)
    Path(path).write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Blazingtable parity fixture">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about="" xmlns:darktable="http://darktable.sf.net/"\n'
        '    darktable:xmp_version="5"\n'
        f'    darktable:history_end="{end}" darktable:iop_order_version="{iop_order_version}">\n'
        '   <darktable:history>\n    <rdf:Seq>\n' + "\n".join(hist) + "\n    </rdf:Seq>\n"
        '   </darktable:history>\n  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n')
    return Path(path)


def synthetic_set(td, count):
    """`count` distinct synthetic DNGs (distinct sensor dims => distinct source hash)."""
    src = td / "synth_src"
    src.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        p = src / f"synth_{i:02d}.dng"
        if not p.exists():
            r = run([GEN, p, 320 + 16 * i, 240 + 16 * i])
            check(f"S5_0a_synth_{i:02d}", r.returncode == 0 and p.exists(), r.stderr[-200:])
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Section 1 — schema parity
# ---------------------------------------------------------------------------
def section_schema():
    print("\n--- Section 1: schema parity (cli --print-schema vs studio --describe) ---")
    schema_run = run([CLI, "--print-schema"])
    check("S1_0a_cli_print_schema", schema_run.returncode == 0, schema_run.stderr[-300:])
    try:
        schema = json.loads(schema_run.stdout)
    except json.JSONDecodeError:
        check("S1_0b_cli_schema_json", False, (schema_run.stderr + schema_run.stdout)[-300:])
        return
    cli_ops = schema.get("x-blazingtable-ops")
    check("S1_1a_cli_ops_present", isinstance(cli_ops, dict) and len(cli_ops) > 0,
          f"{type(cli_ops).__name__}")
    cli_props = schema.get("properties", {})

    with tempfile.TemporaryDirectory() as td:
        d = run([STUDIO, "--store", str(Path(td) / "store"), "--describe"])
        check("S1_0c_studio_describe_rc", d.returncode == 0, d.stderr[-300:])
        try:
            desc = json.loads(d.stdout)
        except json.JSONDecodeError:
            check("S1_0d_studio_describe_json", False, (d.stderr + d.stdout)[-300:])
            return

    studio_ops = desc.get("ops") or {}
    check("S1_1b_studio_ops_present", isinstance(studio_ops, dict) and len(studio_ops) > 0,
          f"{len(studio_ops)} ops")

    missing_ops = sorted(set(cli_ops) - set(studio_ops))
    extra_ops = sorted(set(studio_ops) - set(cli_ops))
    check("S1_2a_zero_missing_ops", not missing_ops, str(missing_ops))
    check("S1_2b_zero_extra_ops", not extra_ops or extra_ops == ["studio_note"], str(extra_ops))
    check("S1_2c_op_count_matches", desc.get("op_count") == len(cli_ops),
          f"describe op_count={desc.get('op_count')} cli={len(cli_ops)}")

    # Per-op, per-param parity: nothing may be silently dropped or retyped.
    fields = ("type", "count", "enum", "alias_of", "optional", "effect")
    missing_params, extra_params, mismatched_params = [], [], []
    for op in sorted(cli_ops):
        cp = (cli_ops[op].get("params") or {})
        sp = (studio_ops.get(op) or {}).get("params") or {}
        for key in sorted(set(cp) - set(sp)):
            missing_params.append(f"{op}.{key}")
        for key in sorted(set(sp) - set(cp)):
            extra_params.append(f"{op}.{key}")
        for key in sorted(set(cp) & set(sp)):
            for f in fields:
                cv, sv = cp[key].get(f), sp[key].get(f)
                if f == "count" and (cv is None or cv == 1) and (sv is None or sv == 1):
                    continue
                if cv != sv:
                    mismatched_params.append(f"{op}.{key}.{f}: cli={cv!r} studio={sv!r}")
    check("S1_3a_zero_missing_params", not missing_params, str(missing_params[:12]))
    check("S1_3b_zero_extra_params", not extra_params, str(extra_params[:12]))
    check("S1_3c_param_metadata_identical", not mismatched_params, str(mismatched_params[:12]))

    mask_flag_bad = [op for op in cli_ops
                     if bool(cli_ops[op].get("mask")) != bool(studio_ops.get(op, {}).get("mask"))]
    mi_flag_bad = [op for op in cli_ops
                   if bool(cli_ops[op].get("multi_instance"))
                   != bool(studio_ops.get(op, {}).get("multi_instance"))]
    check("S1_4a_mask_flags_identical", not mask_flag_bad, str(mask_flag_bad[:12]))
    check("S1_4b_multi_instance_flags_identical", not mi_flag_bad, str(mi_flag_bad[:12]))

    cli_mi = sorted(op for op, m in cli_ops.items() if m.get("multi_instance"))
    check("S1_4c_multi_instance_list_published", sorted(desc.get("multi_instance_ops") or []) == cli_mi,
          f"studio={sorted(desc.get('multi_instance_ops') or [])} cli={cli_mi}")
    check("S1_4d_multi_instance_nonempty", len(cli_mi) >= 1, str(cli_mi))

    # Mask schema: drawn / parametric / raster / AI, on both published surfaces.
    mk = desc.get("mask") or {}
    shapes = set(mk.get("shapes") or [])
    check("S1_5a_mask_drawn_shapes",
          {"ellipse", "circle", "gradient"}.issubset(shapes), str(sorted(shapes)))
    check("S1_5b_mask_parametric_channels",
          {"Jz", "Cz", "hz"}.issubset(set(mk.get("parametric_channels") or [])),
          str(mk.get("parametric_channels")))
    check("S1_5c_mask_raster_reference",
          "rasterfile" in ((mk.get("raster") or {}).get("sources") or []), str(mk.get("raster")))
    check("S1_5d_mask_ai_schema",
          {"subject", "point", "box"}.issubset(set((mk.get("ai") or {}).get("modes") or [])),
          str(mk.get("ai")))

    # The CLI's schema must publish the same mask contract for every maskable op.
    mask_prop = (cli_props.get("ops") or {}).get("items", {}).get("properties", {}).get("mask")
    check("S1_5e_cli_publishes_mask_contract", isinstance(mask_prop, dict) and bool(mask_prop),
          str(mask_prop)[:160])

    for op in AI_OPS:
        check(f"S1_6_{op}_in_both_catalogs", op in cli_ops and op in studio_ops,
              f"cli={op in cli_ops} studio={op in studio_ops}")
    check("S1_6e_ai_ops_are_native",
          all(not (cli_ops[op].get("params") or {}).get("model_path") for op in AI_OPS
              if op in cli_ops),
          "AI ops must not require an ONNX/CoreML model path")

    # studio-only ops are published separately and never masquerade as engine ops.
    check("S1_7a_studio_only_ops_published",
          "studio_note" in (desc.get("studio_ops") or []), str(desc.get("studio_ops")))
    check("S1_7b_studio_only_not_in_engine_catalog", "studio_note" not in cli_ops)

    check("S1_8a_schema_source_declared",
          "print-schema" in str(desc.get("schema_source", "")), str(desc.get("schema_source")))

    # ---- MCP tool surface: <= 30 tools, all reachable, `required` enforced ----
    tools = desc.get("tools") or []
    names = [t.get("name") for t in tools]
    check("S1_9a_tool_count_in_budget", 0 < len(tools) <= 30, f"{len(tools)} tools")
    check("S1_9b_tool_names_unique", len(names) == len(set(names)), str(names))
    check("S1_9c_methods_matches_tools", len(desc.get("methods") or []) == len(tools),
          f"methods={len(desc.get('methods') or [])} tools={len(tools)}")
    schema_bad = [t.get("name") for t in tools
                  if not isinstance(t.get("inputSchema"), dict)
                  or (t["inputSchema"] or {}).get("additionalProperties") is not False]
    check("S1_9d_tool_input_schemas_closed", not schema_bad, str(schema_bad[:8]))

    # Every advertised tool must answer over the line-delimited transport, and
    # every tool that declares `required` fields must reject `{}` — no tool may
    # crash, hang or answer with an unparsable line.
    with tempfile.TemporaryDirectory() as tdx:
        out, err = studio_rpc(Path(tdx) / "store_tools",
                              [{"jsonrpc": "2.0", "id": i, "method": n, "params": {}}
                               for i, n in enumerate(names)])
    framing_ok("S1_9e_all_tools_respond_on_one_line", out, names)
    by_id = {o.get("id"): o for o in out}
    silent = [n for i, n in enumerate(names)
              if i not in by_id or ("result" not in by_id[i] and "error" not in by_id[i])]
    check("S1_9f_all_tools_answer", not silent, str(silent[:8]))
    tolerated = {"studio.describe", "studio.status"}
    lax = [n for i, n in enumerate(names)
           if n not in tolerated and (tools[i].get("inputSchema") or {}).get("required")
           and "result" in (by_id.get(i) or {})]
    check("S1_9g_required_fields_enforced", not lax, str(lax[:8]))
    err_types_seen = {(by_id[i].get("error") or {}).get("data", {}).get("type")
                      for i in range(len(names)) if "error" in (by_id.get(i) or {})}
    check("S1_9h_errors_are_typed",
          err_types_seen and None not in err_types_seen, str(sorted(t for t in err_types_seen if t)))
    return cli_ops, studio_ops


# ---------------------------------------------------------------------------
# Section 2 — behavioural op coverage
# ---------------------------------------------------------------------------
def section_op_coverage(store, raw, cli_ops):
    print("\n--- Section 2: every engine op validates + lowers + is xmp-lossless ---")
    out, err = studio_rpc(store, [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
         "params": {"doc": "cov", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "cov", "expect_head": "*",
                    "ops": [{"op": "exposure", "params": {"ev": 0.0}}],
                    "actor": {"kind": "human", "id": "parity"}}},
        {"jsonrpc": "2.0", "id": 3, "method": "grade.validate",
         "params": {"doc": "cov", "ops": [{"op": op} for op in sorted(cli_ops)]}},
    ])
    check("S2_0_open_and_seed", bool(res(out[1]).get("commit")), (err[-300:] + str(res(out[1]))[:200]))
    v = res(out[2])
    check("S2_1_all_ops_validate", v.get("valid") is True, f"{err_type(out[2])} {v}")
    check("S2_2_all_ops_lower_to_pipeline", v.get("lowers_to_pipeline") is True,
          str(v.get("lowering_error"))[:300])
    check("S2_3_all_ops_xmp_lossless", v.get("xmp_lossless") is True,
          str(v.get("lossy_constructs"))[:300])
    check("S2_4_op_count_is_catalog_size", v.get("op_count") == len(cli_ops),
          f"{v.get('op_count')} vs {len(cli_ops)}")
    return res(out[1]).get("commit", "")


# ---------------------------------------------------------------------------
# Section 3 — end-to-end render / xmp round-trip matrix
# ---------------------------------------------------------------------------
def apply_and_render(store, doc, ops, out_png, ident=10, allow_png=True):
    reqs = [
        {"jsonrpc": "2.0", "id": ident, "method": "doc.open",
         "params": {"doc": doc, "path": str(RAW_IN_USE[0])}},
        {"jsonrpc": "2.0", "id": ident + 1, "method": "grade.apply",
         "params": {"doc": doc, "expect_head": "*", "ops": ops,
                    "actor": {"kind": "agent", "id": "parity-agent", "model": "gpt-5-codex"},
                    "message": "parity matrix"}},
        {"jsonrpc": "2.0", "id": ident + 2, "method": "render",
         "params": {"doc": doc, "branch": "main", "out_path": str(out_png),
                    "output": {"bit_depth": 16, "format": "png"}}},
    ]
    out, err = studio_rpc(store, reqs)
    return out, err


RAW_IN_USE = []


def section_render_matrix(td):
    print("\n--- Section 3: end-to-end render + .xmp round-trip matrix ---")
    raw = RAW_IN_USE[0]

    groups = [
        ("geometry_optics", [
            {"op": "ashift", "params": {"rotation": 0.5, "lensshift_v": 0.01}},
            {"op": "lens", "params": {"k1": 0.02, "auto_lens": False}},
            {"op": "cacorrectrgb", "params": {"radius": 1.2, "strength": 1.0}},
        ]),
        ("denoise_detail", [
            {"op": "denoiseprofile", "params": {"strength": 1.0}},
            {"op": "nlmeans", "params": {"strength": 1.0}},
            {"op": "contrastntexture", "params": {"gain_coarse": 0.1, "gain_fine": 0.1}},
            {"op": "bilat", "params": {"detail": 0.3}},
            {"op": "grain", "params": {"strength": 0.1}},
        ]),
        ("color_tone", [
            {"op": "primaries", "params": {"red_purity": 0.9, "blue_purity": 0.9}},
            {"op": "colorharmonizer", "params": {"anchor_hue": 30.0, "pull_strength": 0.3}},
            {"op": "rgblevels", "params": {"black": 0.01, "white": 0.98}},
            {"op": "splittoning", "params": {"shadow_hue": 200.0, "highlight_hue": 40.0}},
            {"op": "graduatednd", "params": {"density": 0.3, "rotation": 90.0, "offset": 0.1}},
            {"op": "spektrafilm", "params": {"contrast": 1.1, "saturation": 1.05}},
        ]),
        ("masks_drawn", [
            {"op": "exposure", "instance": 0, "params": {"ev": 0.4},
             "mask": {"shapes": [
                 {"type": "ellipse", "cx": 0.4, "cy": 0.5, "rx": 0.2, "ry": 0.15,
                  "rotation_deg": 10.0, "feather": 0.08},
                 {"type": "gradient", "cx": 0.5, "cy": 0.5, "rx": 0.6, "ry": 0.6,
                  "rotation_deg": 0.0, "feather": 0.1, "op": "union"}]}},
            # B1: brush/path shapes carry no radius/rotation/feather slot in
            # darktable's mask_points blob, so they round-trip through
            # `blazingtable:shape_params`. Re-rendering the imported sidecar must
            # reproduce these exact pixels instead of resetting the shapes.
            {"op": "exposure", "instance": 1, "params": {"ev": -0.35},
             "mask": {"shapes": [
                 {"type": "brush", "cx": 0.6, "cy": 0.4, "rx": 0.05, "ry": 0.05,
                  "rotation_deg": 25.0, "feather": 0.11, "opacity": 0.8,
                  "points": [[0.52, 0.5], [0.56, 0.49], [0.6, 0.45], [0.63, 0.41]]}]}},
            {"op": "exposure", "instance": 2, "params": {"ev": 0.2},
             "mask": {"shapes": [
                 {"type": "path", "cx": 0.0, "cy": 0.0, "rx": 0.03, "ry": 0.03,
                  "rotation_deg": -15.0, "feather": 0.21,
                  "points": [[0.2, 0.8], [0.3, 0.75], [0.4, 0.82]]}]}},
            {"op": "colorbalancergb", "instance": 0, "params": {"global_C": 0.2},
             "mask": {"parametric": {"Jz": {"min": 0.0, "low": 0.1, "high": 0.8, "max": 1.0}}}},
        ]),
        ("ai_ops", [
            {"op": "ai_raw_denoise", "params": {"strength": 0.4}},
            {"op": "ai_denoise", "params": {"strength": 0.4, "detail_recovery": 0.35}},
            {"op": "ai_upscale", "params": {"scale": 2, "sharpness": 0.2}},
        ]),
        ("multi_instance", [
            {"op": "exposure", "instance": 0, "params": {"ev": 0.2}},
            {"op": "exposure", "instance": 1, "params": {"ev": -0.1}},
            {"op": "colorbalancergb", "instance": 0, "params": {"global_C": 0.1}},
            {"op": "colorbalancergb", "instance": 1, "params": {"global_C": -0.1}},
        ]),
    ]

    rendered = {}
    for name, ops in groups:
        store = td / f"store_{name}"
        png = td / f"{name}.png"
        out, err = apply_and_render(store, "d", ops, png, ident=10)
        applied, rendered_resp = res(out[1]), res(out[2])
        ok_apply = bool(applied.get("commit"))
        check(f"S3_{name}_apply", ok_apply,
              (err_type(out[1]) + " " + str(out[1])[:240]) if not ok_apply else "")
        if not ok_apply:
            continue
        audit = rendered_resp.get("audit") or {}
        check(f"S3_{name}_render", bool(rendered_resp.get("pixels_sha256")) and png.exists(),
              err[-240:] or str(rendered_resp)[:200])
        check(f"S3_{name}_no_nan", audit.get("nan_count") == 0, str(audit))
        check(f"S3_{name}_no_inf", audit.get("inf_count") == 0, str(audit))
        check(f"S3_{name}_actor_recorded",
              applied.get("actor", {}).get("model") == "gpt-5-codex", str(applied.get("actor")))
        rendered[name] = {"store": store, "png": png, "commit": applied.get("commit", ""),
                          "pixels": rendered_resp.get("pixels_sha256", ""),
                          "graph_hash": rendered_resp.get("graph_hash", ""),
                          "ops": ops}

    # ---- .xmp round-trip on the lossless groups -------------------------
    for name in ("geometry_optics", "denoise_detail", "color_tone", "masks_drawn",
                 "multi_instance", "ai_ops"):
        r = rendered.get(name)
        if not r:
            continue
        xmp = td / f"{name}.xmp"
        out, err = studio_rpc(r["store"], [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d", "path": str(RAW_IN_USE[0])}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.validate",
             "params": {"doc": "d", "commit": r["commit"]}},
            {"jsonrpc": "2.0", "id": 3, "method": "xmp.export",
             "params": {"doc": "d", "branch": "main", "path": str(xmp)}},
            {"jsonrpc": "2.0", "id": 4, "method": "doc.get",
             "params": {"doc": "d", "branch": "main"}},
        ])
        val, exp = res(out[1]), res(out[2])
        lossless = (val.get("lossy_constructs") or [])
        check(f"S3_{name}_validate_lossless", val.get("xmp_lossless") is True, str(lossless)[:200])
        check(f"S3_{name}_xmp_export", xmp.exists() and bool(exp.get("xmp_sha256")),
              f"{err_type(out[2])} {exp.get('warnings')}"[:240])
        if not xmp.exists():
            continue
        # Importing the freshly exported sidecar must reproduce the same graph.
        out2, err2 = studio_rpc(r["store"], [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "imp", "path": str(RAW_IN_USE[0])}},
            # an unborn branch cannot be committed to, so land a seed commit first
            {"jsonrpc": "2.0", "id": 11, "method": "grade.apply",
             "params": {"doc": "imp", "expect_head": "*",
                        "ops": [{"op": "exposure", "params": {"ev": 0.0}}],
                        "actor": {"kind": "system", "id": "parity-seed"}}},
            {"jsonrpc": "2.0", "id": 12, "method": "xmp.import",
             "params": {"doc": "imp", "path": str(xmp), "branch": "roundtrip",
                        "actor": {"kind": "agent", "id": "parity-agent", "model": "gpt-5-codex"}}},
            {"jsonrpc": "2.0", "id": 13, "method": "render",
             "params": {"doc": "imp", "branch": "roundtrip", "cache_only": True}},
            {"jsonrpc": "2.0", "id": 14, "method": "doc.get",
             "params": {"doc": "imp", "branch": "roundtrip"}},
        ])
        check(f"S3_{name}_xmp_import_seed", bool(res(out2[1]).get("commit")),
              f"{err_type(out2[1])} {err2[-160:]}")
        imported = res(out2[2])
        re_render = res(out2[3])
        check(f"S3_{name}_xmp_import", len(imported.get("commit", "")) == 64,
              f"{err_type(out2[2])} {err2[-160:]}")
        check(f"S3_{name}_xmp_roundtrip_pixels_identical",
              re_render.get("pixels_sha256") == r["pixels"],
              f"{re_render.get('pixels_sha256')} vs {r['pixels']}")
        check(f"S3_{name}_xmp_roundtrip_no_nan",
              (re_render.get("audit") or {}).get("nan_count") == 0
              and (re_render.get("audit") or {}).get("inf_count") == 0,
              str(re_render.get("audit")))
        if name == "masks_drawn":
            # B1: every shape parameter the mask JSON can express must survive
            # the .xmp round-trip. darktable's mask_points blob cannot represent
            # brush/path radius+rotation+feather or gradient radii, so this only
            # holds if `blazingtable:shape_params` is emitted and honoured.
            # Both dumps are sensor-space graph masks, so compare them directly.
            def shapes_of(g):
                out_shapes = {}
                for node in (g.get("ops") or {}).get("ops") or []:
                    shapes = (node.get("mask") or {}).get("shapes") or []
                    if shapes:
                        out_shapes[(node["op"], node.get("instance", 0))] = shapes
                return out_shapes

            before = shapes_of(res(out[3]).get("graph") or {})
            after = shapes_of(res(out2[4]).get("graph") or {})
            drift = []
            for key, want_shapes in before.items():
                have_shapes = after.get(key)
                if not have_shapes or len(have_shapes) != len(want_shapes):
                    drift.append(f"{key}: {have_shapes!r} != {want_shapes!r}")
                    continue
                for want, have in zip(want_shapes, have_shapes):
                    for field in ("type", "cx", "cy", "rx", "ry", "rotation_deg",
                                  "feather", "opacity", "op"):
                        wv, hv = want.get(field), have.get(field)
                        if isinstance(wv, (int, float)) or isinstance(hv, (int, float)):
                            if wv is None or hv is None or abs(float(wv) - float(hv)) > 1e-5:
                                drift.append(f"{key}.{field}: {hv!r} != {wv!r}")
                        elif wv != hv:
                            drift.append(f"{key}.{field}: {hv!r} != {wv!r}")
                    wpts, hpts = want.get("points") or [], have.get("points") or []
                    if len(wpts) != len(hpts):
                        drift.append(f"{key}.points: {len(hpts)} != {len(wpts)} vertices")
                    else:
                        for wp, hp in zip(wpts, hpts):
                            if abs(float(wp[0]) - float(hp[0])) > 1e-5 or \
                                    abs(float(wp[1]) - float(hp[1])) > 1e-5:
                                drift.append(f"{key}.points: {hpts!r} != {wpts!r}")
                                break
            check("S3_masks_drawn_xmp_shapes_preserved",
                  bool(before) and not drift, "; ".join(drift)[:400])

    # ---- render.compare + ledger.verify on one store --------------------
    r = rendered.get("color_tone")
    if r:
        out, err = studio_rpc(r["store"], [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d", "path": str(RAW_IN_USE[0])}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d", "expect_head": "*",
                        "ops": [{"op": "exposure", "params": {"ev": 0.5}}],
                        "actor": {"kind": "human", "id": "parity"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "render.compare",
             "params": {"doc": "d", "a": r["commit"], "b": "main"}},
            {"jsonrpc": "2.0", "id": 4, "method": "ledger.verify", "params": {"doc": "d"}},
        ])
        cmp = res(out[2])
        check("S3_compare_renders_both", cmp.get("a") and cmp.get("b"), str(cmp)[:240])
        check("S3_compare_pixels_actually_differ", cmp.get("identical") is False,
              str(cmp.get("identical")))
        led = res(out[3])
        check("S3_ledger_verified", led.get("verified") is True and led.get("ok") is True, str(led)[:240])

    return rendered


def section_raster_ai_masks(td, rendered_masks_store=None):
    print("\n--- Section 3b: raster + AI masks (Studio-only constructs stay loud) ---")
    store = td / "store_mask_extra"
    # A raster mask must match the sensor/rawprepare dimensions (no EXIF rotation).
    raster_src = td / "raster_full_mask.png"
    out_m, _ = apply_and_render(store, "d", [{"op": "flip", "params": {"orientation": 0}}],
                                raster_src, ident=35)
    if not raster_src.exists():
        skip("S3b_raster_mask", "failed to render full-res PNG for raster mask source")
    else:
        ops = [
            {"op": "rasterfile", "instance": 0,
             "params": {"mode": 0, "path": str(raster_src.parent), "file": raster_src.name}},
            {"op": "exposure", "instance": 0, "params": {"ev": 0.3},
             "mask": {"raster": {"source": "rasterfile", "instance": 0}}},
            {"op": "colorbalancergb", "instance": 0, "params": {"global_C": 0.1},
             "mask": {"raster": {"source": "rasterfile", "instance": 0, "invert": True}}},
        ]
        out, err = apply_and_render(store, "d", ops, td / "raster_mask.png", ident=40)
        applied, rr = res(out[1]), res(out[2])
        check("S3b_raster_mask_apply", bool(applied.get("commit")),
              f"{err_type(out[1])} {str(out[1])[:240]}")
        audit = rr.get("audit") or {}
        check("S3b_raster_mask_render", bool(rr.get("pixels_sha256")), err[-200:])
        check("S3b_raster_mask_no_nan_inf",
              audit.get("nan_count") == 0 and audit.get("inf_count") == 0, str(audit))

    # AI mask attached to a regular op: renders natively, and because a
    # per-operation AI mask has no darktable blendop field it must be reported
    # as lossy (never silently dropped on export).
    ops = [
        {"op": "exposure", "instance": 0, "params": {"ev": 0.3},
         "mask": {"ai": {"mode": "subject", "feather": 0.05}}},
        {"op": "colorbalancergb", "instance": 0, "params": {"global_C": 0.15},
         "mask": {"ai": {"mode": "subject", "invert": True}}},
        # A blazingtable-only op: representable in OUR codec, ignored by darktable.
        {"op": "ai_denoise", "params": {"strength": 0.4}},
    ]
    store_ai = td / "store_ai_mask"
    out, err = apply_and_render(store_ai, "d", ops, td / "ai_mask.png", ident=50)
    applied, rr = res(out[1]), res(out[2])
    check("S3b_ai_mask_apply", bool(applied.get("commit")), f"{err_type(out[1])} {str(out[1])[:240]}")
    audit = rr.get("audit") or {}
    check("S3b_ai_mask_render", bool(rr.get("pixels_sha256")), err[-200:])
    check("S3b_ai_mask_no_nan_inf",
          audit.get("nan_count") == 0 and audit.get("inf_count") == 0, str(audit))
    commit = applied.get("commit", "")

    if commit:
        out, err = studio_rpc(store_ai, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d", "path": str(RAW_IN_USE[0])}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.validate",
             "params": {"doc": "d", "commit": commit}},
            {"jsonrpc": "2.0", "id": 3, "method": "xmp.export",
             "params": {"doc": "d", "branch": "main", "path": str(td / "ai_mask.xmp")}},
        ])
        v = res(out[1])
        check("S3b_ai_mask_flagged_lossy",
              v.get("xmp_lossless") is False
              and any(c.startswith("mask_ai:") for c in (v.get("lossy_constructs") or [])),
              str(v.get("lossy_constructs")))
        check("S3b_ai_mask_export_refused", err_type(out[2]) == "XMP_LOSSY_EXPORT", err_type(out[2]))
        check("S3b_ai_mask_refusal_wrote_nothing", not (td / "ai_mask.xmp").exists())

        out, err = studio_rpc(store_ai, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d", "path": str(RAW_IN_USE[0])}},
            {"jsonrpc": "2.0", "id": 2, "method": "xmp.export",
             "params": {"doc": "d", "branch": "main", "path": str(td / "ai_mask.xmp"),
                        "allow_lossy": True}},
        ])
        check("S3b_ai_mask_allow_lossy_succeeds",
              res(out[1]).get("lossless") is False and (td / "ai_mask.xmp").exists(),
              f"{err_type(out[1])} {str(res(out[1]))[:200]}")
        exp = res(out[1])
        codes = [w.get("code") for w in (exp.get("warnings") or [])]
        # B5: ai_* ops are exported but stock darktable ignores them. Say so, and
        # never claim darktable-lossless.
        check("B5a_dt_ignored_blazingtable_only_warned",
              "DT_IGNORED_BLAZINGTABLE_ONLY" in codes
              and exp.get("darktable_lossless") is False,
              f"codes={codes} darktable_lossless={exp.get('darktable_lossless')}")
        check("B5b_ai_only_masks_disable_consumers",
              {"exposure#0", "colorbalancergb#0"}.issubset(set(exp.get("disabled_nodes") or [])),
              str(exp.get("disabled_nodes")))
        rows = xmp_rows(td / "ai_mask.xmp")
        disabled_ok = all((rows.get(k) or {}).get("enabled") is False
                          for k in (("exposure", 0), ("colorbalancergb", 0)))
        check("B5c_disabled_consumer_rows_in_xmp", disabled_ok,
              str({k: (rows.get(k) or {}).get("enabled") for k in (("exposure", 0), ("colorbalancergb", 0))}))

    # B4: `ai_mask export_png` is an interchange matte: rawprepare dimensions in
    # sensor orientation, canonical 0..1 (peak must be full scale, not the 0.85
    # render opacity), and doc.inspect publishes the size `rasterfile` demands.
    png_ai = td / "ai_mask_canonical.png"
    out_be, err_be = studio_rpc(td / "store_ai_png", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
         "params": {"doc": "d", "path": str(RAW_IN_USE[0])}},
        {"jsonrpc": "2.0", "id": 2, "method": "doc.inspect", "params": {"doc": "d"}},
        {"jsonrpc": "2.0", "id": 3, "method": "grade.apply",
         "params": {"doc": "d", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "ai_mask",
                             "params": {"mode": "subject", "export_png": str(png_ai)}}]}},
        {"jsonrpc": "2.0", "id": 4, "method": "render",
         "params": {"doc": "d", "branch": "main",
                    "out_path": str(td / "ai_mask_canonical_render.png"),
                    "output": {"format": "png", "bit_depth": 8}}},
    ], timeout=1800)
    exif_be = res(out_be[1]).get("exif") or {}
    rawprepare = exif_be.get("rawprepare")
    check("B4h_inspect_exposes_rawprepare",
          isinstance(rawprepare, list) and len(rawprepare) == 2
          and all(int(v) > 0 for v in rawprepare), str(exif_be)[:240])
    check("B4i_ai_mask_export_render",
          bool(res(out_be[2]).get("commit")) and bool(res(out_be[3]).get("pixels_sha256")),
          f"{err_type(out_be[2])} {err_be[-200:]}")
    if png_ai.exists() and isinstance(rawprepare, list):
        dims = png_dims(png_ai)
        check("B4j_ai_mask_png_sensor_geometry",
              list(dims) == [int(v) for v in rawprepare],
              f"{dims} vs rawprepare={rawprepare}")
        peak = bmp_peak_8bit(png_ai, td)
        check("B4k_ai_mask_png_canonical_peak", peak >= 250,
              f"peak={peak} (a baked 0.85 opacity would peak at ~217)")
    else:
        skip("B4j_ai_mask_png_sensor_geometry", "ai_mask export_png did not produce a PNG")
        skip("B4k_ai_mask_png_canonical_peak", "ai_mask export_png did not produce a PNG")


def section_studio_note(td):
    print("\n--- Section 3c: studio_note stays Studio-only ---")
    store = td / "store_note"
    out, err = studio_rpc(store, [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
         "params": {"doc": "d", "path": str(RAW_IN_USE[0])}},
        {"jsonrpc": "2.0", "id": 11, "method": "grade.apply",
         "params": {"doc": "d", "expect_head": "*",
                    "ops": [{"op": "exposure", "params": {"ev": 0.2}}],
                    "actor": {"kind": "system", "id": "parity-seed"}}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.validate",
         "params": {"doc": "d", "ops": [{"op": "exposure", "params": {"ev": 0.2}},
                                        {"op": "studio_note", "text": "agent annotation"}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "grade.apply",
         "params": {"doc": "d", "expect_head": "*",
                    "ops": [{"op": "exposure", "params": {"ev": 0.2}},
                            {"op": "studio_note", "text": "agent annotation"}],
                    "actor": {"kind": "agent", "id": "parity-agent", "model": "gpt-5-codex"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "xmp.export",
         "params": {"doc": "d", "branch": "main", "path": str(td / "note.xmp")}},
    ])
    check("S3c_studio_note_seed", bool(res(out[1]).get("commit")), err[-200:])
    v = res(out[2])
    check("S3c_studio_note_valid", v.get("valid") is True, str(v)[:240])
    check("S3c_studio_note_not_xmp_lossless",
          v.get("xmp_lossless") is False
          and any(c.startswith("studio_only_op:studio_note") for c in (v.get("lossy_constructs") or [])),
          str(v.get("lossy_constructs")))
    check("S3c_studio_note_not_operable", v.get("lowers_to_pipeline") is False,
          str(v.get("lowering_error"))[:200])
    check("S3c_studio_note_apply", bool(res(out[3]).get("commit")),
          f"{err_type(out[3])} {str(out[3])[:200]}")
    check("S3c_studio_note_export_refused", err_type(out[4]) == "XMP_LOSSY_EXPORT", err_type(out[4]))
    check("S3c_studio_note_refusal_wrote_nothing", not (td / "note.xmp").exists())


# ---------------------------------------------------------------------------
# Section 5 - MCP verbs: patch, close/LRU, cull, inspect, style, batch
# ---------------------------------------------------------------------------
AGENT_A = {"kind": "agent", "id": "parity-agent", "model": "claude-opus-4"}
AGENT_B = {"kind": "agent", "id": "parity-agent-2", "model": "claude-sonnet-4"}


def section_agent_verbs(td):
    print("\n--- Section 5: agent verbs (patch / close+LRU / cull / inspect / style / batch) ---")
    raw = RAW_IN_USE[0]
    raw_label = raw.relative_to(CORPUS) if CORPUS.is_dir() and CORPUS in raw.parents else raw.name

    # -- 5.1 grade.apply replaces the whole graph, grade.patch edits it ---------
    base_ops = [{"op": "exposure", "instance": 0, "params": {"exposure": 0.1}},
                {"op": "toneequal", "instance": 0, "params": {"smoothing": 1.0}}]
    out, err = studio_rpc(td / "store_patch", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
         "params": {"doc": "p", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_A, "ops": base_ops}},
        {"jsonrpc": "2.0", "id": 3, "method": "doc.get", "params": {"doc": "p"}},
        # full-graph replacement: the toneequal node must disappear
        {"jsonrpc": "2.0", "id": 4, "method": "grade.apply",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.2}}]}},
        {"jsonrpc": "2.0", "id": 5, "method": "doc.get", "params": {"doc": "p"}},
        # incremental, provenance-carrying edit
        {"jsonrpc": "2.0", "id": 6, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "add_instance", "op": "toneequal",
                               "instance": 0, "params": {"smoothing": 2.5}}]}},
        {"jsonrpc": "2.0", "id": 7, "method": "doc.get", "params": {"doc": "p"}},
        {"jsonrpc": "2.0", "id": 8, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "set", "op": "toneequal", "instance": 0,
                               "params": {"smoothing": 3.0}}]}},
        {"jsonrpc": "2.0", "id": 9, "method": "doc.get", "params": {"doc": "p"}},
        {"jsonrpc": "2.0", "id": 10, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "disable", "op": "toneequal", "instance": 0}]}},
        {"jsonrpc": "2.0", "id": 11, "method": "doc.get", "params": {"doc": "p"}},
        {"jsonrpc": "2.0", "id": 12, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "enable", "op": "toneequal", "instance": 0},
                              {"action": "add_instance", "op": "toneequal",
                               "instance": 1, "params": {"smoothing": 1.5}}]}},
        {"jsonrpc": "2.0", "id": 13, "method": "doc.get", "params": {"doc": "p"}},
        {"jsonrpc": "2.0", "id": 14, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "remove", "op": "toneequal", "instance": 1}]}},
        {"jsonrpc": "2.0", "id": 15, "method": "doc.get", "params": {"doc": "p"}},
        # error paths: unknown action, unknown instance, stale head
        {"jsonrpc": "2.0", "id": 16, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "explode", "op": "exposure"}]}},
        {"jsonrpc": "2.0", "id": 17, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "remove", "op": "toneequal", "instance": 7}]}},
        {"jsonrpc": "2.0", "id": 18, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "0" * 64, "actor": AGENT_B,
                    "patches": [{"action": "set", "op": "exposure", "params": {"exposure": 0.5}}]}},
    ])
    framing_ok("S5_1a_patch_framing", out, [f"id={i}" for i in range(1, 19)])
    applied = res(out[1])
    replaced = res(out[3])
    ops_after_apply = (res(out[4]).get("graph") or {}).get("ops", {}).get("ops") or []
    check("S5_1b_apply_replaces_graph",
          applied.get("commit") and [o["op"] for o in ops_after_apply] == ["exposure"],
          str([o.get("op") for o in ops_after_apply]))
    check("S5_1c_apply_moves_head", replaced.get("commit") != applied.get("commit"),
          f"{str(applied.get('commit'))[:12]} -> {str(replaced.get('commit'))[:12]}")

    def graph_ops(idx):
        return (res(out[idx]).get("graph") or {}).get("ops", {}).get("ops") or []

    def node(idx, op, inst=0):
        for o in graph_ops(idx):
            if o.get("op") == op and int(o.get("instance") or 0) == inst:
                return o
        return {}

    patched = res(out[5])
    check("S5_1d_patch_adds_instance", node(6, "toneequal", 0).get("params") and
          len(graph_ops(6)) == 2, str([o.get("op") for o in graph_ops(6)]))
    check("S5_1e_patch_set_changes_params",
          abs(float((node(8, "toneequal").get("params") or {}).get("smoothing", -1)) - 3.0) < 1e-4,
          str(node(8, "toneequal").get("params")))
    check("S5_1f_patch_disable_and_enable",
          node(10, "toneequal").get("enabled") is False
          and node(12, "toneequal").get("enabled") is True,
          f"disable={node(10, 'toneequal').get('enabled')} enable={node(12, 'toneequal').get('enabled')}")
    check("S5_1g_patch_multiple_instances",
          len([o for o in graph_ops(12) if o.get("op") == "toneequal"]) == 2,
          str([(o.get("op"), o.get("instance")) for o in graph_ops(12)]))
    check("S5_1h_patch_removes_instance",
          len([o for o in graph_ops(14) if o.get("op") == "toneequal"]) == 1,
          str([(o.get("op"), o.get("instance")) for o in graph_ops(14)]))
    check("S5_1i_patch_reports_changed_ops",
          bool(patched.get("changed_ops")) and "toneequal#0" in (patched.get("changed_ops") or []),
          str(patched.get("changed_ops")))
    check("S5_1j_patch_rejects_bad_action", err_type(out[15]) == "INVALID_PARAM", str(out[15])[:200])
    check("S5_1k_patch_rejects_missing_instance",
          err_type(out[16]) == "INVALID_PARAM", str(out[16])[:200])
    stale = out[17].get("error") or {}
    check("S5_1l_patch_expect_head_cas",
          stale.get("code") == 40900 and err_type(out[17]) == "REVISION_CONFLICT",
          str(stale)[:200])

    # B3 (field report): a mask-only `set` needs no `params` object at all, yet a
    # genuinely unknown op parameter must still be rejected (no blanket leniency).
    out_p, _ = studio_rpc(td / "store_patch", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "p", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "set", "op": "exposure", "instance": 0,
                               "mask": {"space": "sensor", "shapes": [
                                   {"type": "ellipse", "cx": 0.5, "cy": 0.5,
                                    "rx": 0.2, "ry": 0.2, "feather": 0.06}]}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "doc.get", "params": {"doc": "p"}},
        # a real typo must still be UNKNOWN_FIELD -> INVALID_PARAM
        {"jsonrpc": "2.0", "id": 4, "method": "grade.patch",
         "params": {"doc": "p", "expect_head": "*", "actor": AGENT_B,
                    "patches": [{"action": "set", "op": "exposure", "instance": 0,
                               "params": {"definitely_not_a_param": 1}}]}},
    ])
    applied_mask_only = res(out_p[1])
    exposure_after = {}
    for o in (res(out_p[2]).get("graph") or {}).get("ops", {}).get("ops") or []:
        if o.get("op") == "exposure" and int(o.get("instance") or 0) == 0:
            exposure_after = o
    mask_after = exposure_after.get("mask") or {}
    check("B3a_patch_mask_only_set",
          bool(applied_mask_only.get("commit"))
          and bool((mask_after.get("shapes") or []))
          and "exposure" in (exposure_after.get("params") or {}),
          f"{err_type(out_p[1])} commit={str(applied_mask_only.get('commit'))[:12]} "
          f"mask={str(mask_after)[:180]}")
    check("B3b_patch_mask_only_keeps_params",
          set(exposure_after.get("params") or {}) == {"exposure"}
          and abs(float((exposure_after.get("params") or {}).get("exposure", -1)) - 0.2) < 1e-5,
          str(exposure_after.get("params"))[:200])
    # Unknown op parameters are `UNKNOWN_FIELD` everywhere (grade.apply /
    # grade.validate / grade.patch), per rpc-and-mcp.md — not a generic
    # INVALID_PARAM, and never silently dropped.
    check("B3c_patch_rejects_unknown_param",
          err_type(out_p[3]) == "UNKNOWN_FIELD" and "definitely_not_a_param" in str(out_p[3]),
          str(out_p[3])[:240])

    # provenance: one ledger entry per applied/patch commit, actor preserved
    outl, _ = studio_rpc(td / "store_patch", [
        {"jsonrpc": "2.0", "id": 0, "method": "doc.open", "params": {"doc": "p", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 1, "method": "ledger.list", "params": {"doc": "p", "limit": 50}},
        {"jsonrpc": "2.0", "id": 2, "method": "ledger.verify", "params": {"doc": "p"}},
    ])
    entries = res(outl[1]).get("entries") or []
    actors = [((e.get("actor") or {}).get("id")) for e in entries]
    check("S5_1m_ledger_records_every_commit", len(entries) >= 7, f"{len(entries)} entries")
    check("S5_1n_ledger_preserves_actor", actors.count("parity-agent") == 2
          and actors.count("parity-agent-2") >= 5, str(actors))
    check("S5_1o_ledger_verifies", res(outl[2]).get("verified") is True, str(outl[2])[:200])

    # -- 5.2 doc.close + decoded-source LRU ------------------------------------
    verbs = {"single_source_cache_bytes": None, "lru": {}, "raw_label": str(raw_label)}
    srcs = synthetic_set(td, 8)
    out1, _ = studio_rpc(td / "store_lru_single", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "s0", "path": str(srcs[0])}},
        {"jsonrpc": "2.0", "id": 2, "method": "render",
         "params": {"doc": "s0", "out_path": str(td / "lru_s0.png"),
                    "output": {"format": "png", "width": 64}}},
        {"jsonrpc": "2.0", "id": 3, "method": "studio.status", "params": {}},
    ])
    single = res(out1[2])
    single_bytes = int(single.get("cache_bytes") or 0)
    verbs["single_source_cache_bytes"] = single_bytes
    check("S5_2a_single_source_cache_measured",
          single_bytes > 0 and single.get("cached_sources") == 1, str(single)[:240])

    reqs, req_ids, statuses = [], 0, []

    def add(method, params):
        nonlocal req_ids
        req_ids += 1
        reqs.append({"jsonrpc": "2.0", "id": req_ids, "method": method, "params": params})
        return req_ids

    first_render = None
    for k, p in enumerate(srcs):
        add("doc.open", {"doc": f"r{k}", "path": str(p)})
        add("grade.apply", {"doc": f"r{k}", "expect_head": "*", "actor": AGENT_A,
                            "ops": [{"op": "exposure", "params": {"exposure": 0.05 * k}}]})
        rid = add("render", {"doc": f"r{k}", "out_path": str(td / f"lru_r{k}.png"),
                             "output": {"format": "png", "width": 64}})
        if k == 0:
            first_render = rid
        statuses.append(add("studio.status", {}))
    # doc 0's pixels are long evicted by now: rendering it must transparently re-decode
    rerender = add("render", {"doc": "r0", "out_path": str(td / "lru_r0_again.png"),
                              "output": {"format": "png", "width": 64}})
    statuses.append(add("studio.status", {}))
    for k in range(len(srcs)):
        add("doc.close", {"doc": f"r{k}"})
    closed_status = add("studio.status", {})
    ghost_close = add("doc.close", {"doc": "ghost"})
    ghost_get = add("doc.get", {"doc": "ghost"})

    out2, err2 = studio_rpc(td / "store_lru", reqs,
                            extra=("--max-cached-sources", 4))
    framing_ok("S5_2b_lru_framing", out2, reqs)
    by_id = {o.get("id"): o for o in out2}
    status_docs = [res(by_id[s]) for s in statuses]
    cached = [int(s.get("cached_sources") or 0) for s in status_docs]
    cache_bytes = [int(s.get("cache_bytes") or 0) for s in status_docs]
    check("S5_2c_lru_bounded_sources", max(cached) <= 4, str(cached))
    check("S5_2d_lru_evicts", int(status_docs[-1].get("cache_evictions") or 0) > 0,
          str(status_docs[-1].get("cache_evictions")))
    per_source_bytes = cache_bytes[0]   # first status: exactly one cached source
    # synthetic_set grows dimensions up to 432x352 (2 bytes/px = 304,128 bytes)
    max_synth_bytes = (320 + 16 * (len(srcs) - 1)) * (240 + 16 * (len(srcs) - 1)) * 2
    check("S5_2e_lru_bounded_bytes",
          per_source_bytes > 0 and max(cache_bytes) <= 4 * max_synth_bytes
          and max(cache_bytes) >= per_source_bytes,
          f"max={max(cache_bytes)} 1-src={per_source_bytes} max-4-synth={4 * max_synth_bytes}")
    check("S5_2f_docs_stay_open_while_pixels_evict",
          int(status_docs[-1].get("open_docs") or 0) == len(srcs),
          str(status_docs[-1]))
    check("S5_2g_render_after_eviction_transparent",
          res(by_id[rerender]).get("pixels_sha256") == res(by_id[first_render]).get("pixels_sha256"),
          f"{str(res(by_id[first_render]).get('pixels_sha256'))[:12]} vs "
          f"{str(res(by_id[rerender]).get('pixels_sha256'))[:12]}")
    check("S5_2h_render_after_eviction_redecodes",
          int(res(by_id[rerender]).get("decode_count") or 0)
          == int(res(by_id[first_render]).get("decode_count") or 0) + len(srcs),
          f"{res(by_id[first_render]).get('decode_count')} -> {res(by_id[rerender]).get('decode_count')}")
    closed = res(by_id[closed_status])
    check("S5_2i_doc_close_releases_everything",
          int(closed.get("cached_sources") or 0) == 0 and int(closed.get("cache_bytes") or 0) == 0
          and int(closed.get("open_docs") or 0) == 0, str(closed))
    check("S5_2j_close_unknown_doc_typed", err_type(by_id[ghost_close]) == "DOC_NOT_FOUND",
          str(by_id[ghost_close])[:160])
    check("S5_2k_closed_doc_unreachable", err_type(by_id[ghost_get]) == "DOC_NOT_FOUND",
          str(by_id[ghost_get])[:160])
    verbs["lru"] = {"cached_max": max(cached), "cache_bytes_max": max(cache_bytes),
                    "single_bytes": single_bytes,
                    "evictions": int(status_docs[-1].get("cache_evictions") or 0),
                    "open_docs": int(status_docs[-1].get("open_docs") or 0),
                    "metal_bytes_max": max(int(s.get("metal_allocated_bytes") or 0)
                                           for s in status_docs),
                    "elapsed_s": round(float(res(by_id[statuses[-1]]).get("elapsed_ms") or 0) / 1000.0, 2)}

    # -- 5.3 shoot.cull -------------------------------------------------------
    cull_dir = CORPUS if CORPUS.is_dir() else td / "synth_src"
    empty_dir = td / "empty_dir"
    empty_dir.mkdir(exist_ok=True)
    before = corpus_listing(cull_dir)
    cull_file = sorted(p for p in cull_dir.rglob("*") if p.is_file() and p.suffix.lower() in RAW_EXT)[0]
    out3, _ = studio_rpc(td / "store_cull", [
        {"jsonrpc": "2.0", "id": 1, "method": "shoot.cull",
         "params": {"path": str(cull_dir), "limit": 6}},
        {"jsonrpc": "2.0", "id": 2, "method": "shoot.cull",
         "params": {"path": str(cull_file), "limit": 1}},
        {"jsonrpc": "2.0", "id": 3, "method": "shoot.cull", "params": {}},
        {"jsonrpc": "2.0", "id": 4, "method": "shoot.cull", "params": {"path": str(empty_dir)}},
    ], timeout=1800)
    framing_ok("S5_3a_cull_single_line_framing", out3, [1, 2, 3, 4])
    cull = res(out3[0])
    items = cull.get("items") or []
    summary = cull.get("summary") or {}
    check("S5_3b_cull_counts", cull.get("read_only") is True and len(items) == 6,
          f"read_only={cull.get('read_only')} items={len(items)}")
    check("S5_3c_cull_summary_consistent",
          sum(int(v or 0) for k, v in summary.items() if isinstance(v, int)) == len(items),
          str(summary))
    fields = {"pick_flag", "focus_sharpness", "face_count", "eyes_open", "mean_luma",
              "clip_hi_pct", "dynamic_range_stops", "suggested_ev", "ok", "path"}
    missing = [sorted(fields - set(i)) for i in items if not fields.issubset(i)]
    check("S5_3d_cull_item_fields", not missing, str(missing[:2]))
    check("S5_3e_cull_single_file",
          len(res(out3[1]).get("items") or []) == 1
          and str(cull_file) in str(res(out3[1]).get("items")), str(out3[1])[:200])
    check("S5_3f_cull_requires_path", err_type(out3[2]) == "INVALID_PARAM", str(out3[2])[:200])
    check("S5_3g_cull_empty_dir_typed", err_type(out3[3]) == "INVALID_PARAM", str(out3[3])[:200])
    check("S5_3h_cull_read_only", corpus_listing(cull_dir) == before,
          "cull mutated the source directory")
    check("S5_3i_cull_reports_timing", float(cull.get("total_ms") or 0) > 0,
          str(cull.get("total_ms")))

    # -- 5.4 doc.inspect + render(include_metrics) -----------------------------
    out4, _ = studio_rpc(td / "store_inspect", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "i", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "i", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.3}},
                            {"op": "toneequal", "params": {"smoothing": 2.0}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "render",
         "params": {"doc": "i", "out_path": str(td / "plain.png"),
                    "output": {"format": "png", "bit_depth": 8}}},
        {"jsonrpc": "2.0", "id": 4, "method": "render",
         "params": {"doc": "i", "out_path": str(td / "metrics.png"),
                    "output": {"format": "png", "bit_depth": 8}, "include_metrics": True}},
        {"jsonrpc": "2.0", "id": 5, "method": "doc.inspect", "params": {"doc": "i"}},
        {"jsonrpc": "2.0", "id": 6, "method": "doc.inspect", "params": {"doc": "i", "branch": "nope"}},
    ])
    plain, metered, inspected = res(out4[2]), res(out4[3]), res(out4[4])
    check("S5_4a_render_metrics_opt_in", "metrics" not in plain and plain.get("width", 0) > 0,
          str(sorted(plain))[:200])
    check("S5_4b_render_metrics_shape",
          plain.get("pixels_sha256") == metered.get("pixels_sha256")
          and int((metered.get("metrics") or {}).get("samples") or 0) > 0, str(metered.get("metrics"))[:240])
    met = metered.get("metrics") or {}
    check("S5_4c_render_metrics_ordered",
          met.get("p01", 1) <= met.get("p50", 0) <= met.get("p99", 0)
          and met.get("nan_count") == 0 and met.get("inf_count") == 0
          and 0.0 <= met.get("highlight_clip_pct", -1) <= 100.0,
          str(met)[:240])
    check("S5_4d_inspect_no_file_written",
          inspected.get("output_path") is None and "file_sha256" not in inspected,
          str(sorted(inspected))[:240])
    check("S5_4e_inspect_reports_graph_and_exif",
          int(inspected.get("op_count") or 0) == 2
          and bool(inspected.get("exif")) and "audit" in inspected,
          str(sorted(inspected))[:240])
    check("S5_4f_inspect_metrics_match_render",
          (inspected.get("metrics") or {}).get("samples") == met.get("samples"),
          f"{str((inspected.get('metrics') or {}).get('samples'))} vs {str(met.get('samples'))}")
    check("S5_4g_inspect_unknown_branch_typed", "error" in out4[5], str(out4[5])[:160])

    # F1: `doc.open` names a branch but lands no commit (an unborn document).
    # Inspecting it must describe the neutral baseline instead of failing or
    # forcing the caller to land a junk commit — while an explicitly named
    # branch that does not exist stays an error (S5_4g).
    out4b, _ = studio_rpc(td / "store_inspect_unborn", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "u", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "doc.inspect", "params": {"doc": "u"}},
        {"jsonrpc": "2.0", "id": 3, "method": "doc.inspect", "params": {"doc": "u", "branch": "HEAD"}},
    ])
    fresh = res(out4b[1])
    check("S5_4h_inspect_unborn_reports_baseline",
          not out4b[1].get("error") and fresh.get("unborn") is True
          and fresh.get("commit") == "" and bool(fresh.get("hint"))
          and int(fresh.get("op_count") or 0) >= 1
          and fresh.get("output_path") is None
          and res(out4b[2]).get("unborn") is True,
          str(fresh)[:240])

    # F5: parametric-mask spatial refinement (`feather` / `blur`, blendop v14)
    # must actually reach the GPU. With it ignored (pre-fix) the two renders were
    # pixel-identical because nothing changed the mask raster.
    def param_masked(feather):
        return {"op": "exposure", "params": {"exposure": 0.6},
                "mask": {"space": "sensor", "parametric": {
                    "Jz": {"min": 0.0, "low": 0.42, "high": 0.58, "max": 1.0},
                    "feather": feather, "blur": 0.0}}}

    store_f5 = td / "store_f5"
    out_f0, _ = apply_and_render(store_f5, "d", [param_masked(0.0)],
                                 td / "F5_feather0.png", ident=80)
    out_f8, _ = apply_and_render(store_f5, "d", [param_masked(8.0)],
                                 td / "F5_feather8.png", ident=80)
    px0 = res(out_f0[2]).get("pixels_sha256") or ""
    px8 = res(out_f8[2]).get("pixels_sha256") or ""
    check("F5a_parametric_feather_changes_pixels",
          bool(px0) and bool(px8) and px0 != px8, f"{px0[:16]} vs {px8[:16]}")
    out_f5g, _ = studio_rpc(store_f5, [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "d", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "doc.get", "params": {"doc": "d"}},
    ])
    f5_param = (((((res(out_f5g[1]).get("graph") or {}).get("ops") or {}).get("ops") or [{}])[0]
                 .get("mask") or {}).get("parametric") or {})
    check("F5b_parametric_feather_in_graph",
          abs(float(f5_param.get("feather") or -1) - 8.0) < 1e-6, str(f5_param)[:240])

    # -- 5.5 style.apply (CAS + ledger) ---------------------------------------
    style_path = td / "parity_style.dtstyle"
    style_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<darktable_style version="1.0">'
        '<info><name>parity_style</name></info><style>\n'
        '<plugin><num>0</num><module>7</module><operation>exposure</operation>'
        '<op_params>%s</op_params><enabled>1</enabled>'
        '<blendop_params></blendop_params><blendop_version>14</blendop_version>'
        '<multi_priority>0</multi_priority><multi_name>style_exp</multi_name></plugin>\n'
        '</style></darktable_style>\n'
        % struct.pack("<iffffii", 0, 0.0, 0.9, 50.0, -4.0, 0, 0).hex())
    out5, _ = studio_rpc(td / "store_style", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "s", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "s", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "diffuse", "params": {"iterations": 1}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "style.apply",
         "params": {"doc": "s", "expect_head": "*", "style": str(style_path),
                    "overwrite": True, "actor": AGENT_B}},
        {"jsonrpc": "2.0", "id": 4, "method": "doc.get", "params": {"doc": "s"}},
        {"jsonrpc": "2.0", "id": 5, "method": "style.apply",
         "params": {"doc": "s", "expect_head": "0" * 64, "style": str(style_path),
                    "actor": AGENT_B}},
        {"jsonrpc": "2.0", "id": 6, "method": "style.apply",
         "params": {"doc": "s", "expect_head": "*", "style": str(td / "missing.dtstyle"),
                    "actor": AGENT_B}},
        {"jsonrpc": "2.0", "id": 7, "method": "ledger.list", "params": {"doc": "s", "limit": 10}},
    ])
    styled = res(out5[2])
    ops5 = (res(out5[3]).get("graph") or {}).get("ops", {}).get("ops") or []
    exp5 = next((o for o in ops5 if o.get("op") == "exposure"), {})
    check("S5_5a_style_apply_commit", bool(styled.get("commit")) and bool(styled.get("prev_commit")),
          str(styled)[:200])
    check("S5_5b_style_apply_changed_ops",
          "exposure#0" in (styled.get("changed_ops") or []), str(styled.get("changed_ops")))
    check("S5_5c_style_apply_params",
          abs(float((exp5.get("params") or {}).get("exposure", 0)) - 0.9) < 1e-4,
          str(exp5.get("params")))
    check("S5_5d_style_overwrite_replaces_graph",
          {o.get("op") for o in ops5} == {"flip", "exposure"},
          str([o.get("op") for o in ops5]))
    check("S5_5e_style_apply_expect_head_cas",
          err_type(out5[4]) == "REVISION_CONFLICT", str(out5[4])[:160])
    check("S5_5f_style_missing_typed", err_type(out5[5]) == "INVALID_PARAM", str(out5[5])[:200])
    style_entries = res(out5[6]).get("entries") or []
    check("S5_5g_style_apply_ledgered",
          any(e.get("message") == "style.apply" and (e.get("actor") or {}).get("id") == "parity-agent-2"
              for e in style_entries), str([e.get("message") for e in style_entries]))

    # -- 5.6 batch.apply ------------------------------------------------------
    batch_src = synthetic_set(td, 4)
    out_dir = td / "batch_out"
    out6, _ = studio_rpc(td / "store_batch", [
        {"jsonrpc": "2.0", "id": 1, "method": "batch.apply",
         "params": {"paths": [str(p) for p in batch_src], "out_dir": str(out_dir),
                    "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.4}}],
                    "output": {"format": "png", "width": 128}}},
        {"jsonrpc": "2.0", "id": 2, "method": "batch.apply",
         "params": {"paths": [str(p) for p in batch_src], "out_dir": str(batch_src[0].parent),
                    "actor": AGENT_A, "ops": [], "output": {"format": "png", "width": 64}}},
    ], timeout=1800)
    batch = res(out6[0])
    batch_items = batch.get("results") or []
    check("S5_6a_batch_applies_all",
          int(batch.get("count") or 0) == len(batch_src)
          and int(batch.get("ok_count") or 0) == len(batch_src)
          and all(i.get("ok") for i in batch_items),
          f"{len(batch_items)} results, {str(batch_items[:1])[:200]}")
    check("S5_6b_batch_read_only_sources", batch.get("read_only_sources") is True, str(batch)[:200])
    check("S5_6c_batch_writes_outputs",
          all(Path(i["output_path"]).exists() for i in batch_items if i.get("output_path")),
          str([i.get("output_path") for i in batch_items])[:240])
    check("S5_6d_batch_distinct_inputs_valid_graphs",
          all(len(i.get("graph_hash") or "") == 64 for i in batch_items)
          and len({i.get("graph_hash") for i in batch_items}) == len(batch_src),
          str({i.get("graph_hash") for i in batch_items}))
    refused = res(out6[1])
    check("S5_6e_batch_refuses_source_dir_out_dir",
          refused.get("ok_count") == 0 and refused.get("fail_count") == len(batch_src)
          and all("out_dir" in (i.get("error") or "") for i in (refused.get("results") or [])),
          str(refused.get("results"))[:240])
    left = [p.name for p in batch_src[0].parent.iterdir()
            if p.suffix.lower() in {".png", ".xmp", ".jpg"}]
    check("S5_6f_batch_wrote_nothing_next_to_sources", not left, str(left))
    return verbs

# ---------------------------------------------------------------------------
# Section 6 - pilot regressions B1..B7
# ---------------------------------------------------------------------------
def rows_as_list(rows, extra=()):
    out = []
    for (op, inst), r in rows.items():
        out.append({"op": op, "inst": inst, "params": r["params"], "blendop": r["blendop"],
                    "blendop_version": r["blendop_version"], "modversion": r["modversion"],
                    "enabled": r["enabled"], "multi_name": r["multi_name"]})
    out.extend(extra)
    return out


def section_pilot_regressions(td, verbs):
    print("\n--- Section 6: pilot regressions B1-B7 ---")
    raw = RAW_IN_USE[0]
    exposure_seed = {"op": "exposure", "modversion": 7, "inst": 0,
                     "params": struct.pack("<iffffii", 0, 0.0, 0.0, 50.0, -4.0, 0, 0)}
    no_mask = bytes(420)

    # -- B1: toneequal v2 72-byte layout + guided-filter defaults -------------
    te = bytearray(72)
    for i, v in enumerate([-3.0, -2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0]):
        struct.pack_into("<f", te, i * 4, v)
    struct.pack_into("<f", te, 36, 5.0)    # exposure_inf, the guided-filter working LDR range
    struct.pack_into("<f", te, 40, 3.0)    # smoothing (sigma of the guided blur)
    struct.pack_into("<f", te, 44, 5.0)    # feathering
    struct.pack_into("<f", te, 48, 0.0)
    struct.pack_into("<f", te, 52, 2.0)    # contrast_boost
    struct.pack_into("<f", te, 56, 0.75)   # exposure_boost
    struct.pack_into("<iii", te, 60, 4, 5, 1)
    b1_in = write_xmp(td / "B1_toneequal.xmp", [
        exposure_seed,
        {"op": "toneequal", "modversion": 2, "inst": 0, "params": bytes(te), "blendop": no_mask},
    ])
    corrupt = "gz03" + base64.b64encode(gzip_wrapped(bytes(te))).decode()
    b1_bad = write_xmp(td / "B1_toneequal_corrupt.xmp", [
        {"op": "toneequal", "modversion": 2, "inst": 0, "params": corrupt, "blendop": no_mask},
    ])
    out, _ = studio_rpc(td / "store_b1", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b1", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "b1", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.0}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "xmp.import",
         "params": {"doc": "b1", "branch": "b1", "path": str(b1_in)}},
        {"jsonrpc": "2.0", "id": 4, "method": "grade.validate", "params": {"doc": "b1", "branch": "b1"}},
        {"jsonrpc": "2.0", "id": 5, "method": "xmp.export",
         "params": {"doc": "b1", "branch": "b1", "path": str(td / "B1_out.xmp")}},
        {"jsonrpc": "2.0", "id": 6, "method": "xmp.import",
         "params": {"doc": "b1", "branch": "b1bad", "path": str(b1_bad)}},
    ])
    imported, valid = res(out[2]), res(out[3])
    check("B1a_toneequal_import_clean",
          imported.get("commit") and not (imported.get("warnings") or []),
          str(imported.get("warnings"))[:240])
    check("B1b_toneequal_validates_lossless", valid.get("xmp_lossless") is True, str(valid)[:240])
    out_rows = xmp_rows(td / "B1_out.xmp") if (td / "B1_out.xmp").exists() else {}
    te_out = (out_rows.get(("toneequal", 0)) or {})
    te_bytes = te_out.get("params") or b""
    evs = [struct.unpack_from("<f", te_bytes, i * 4)[0] for i in range(9)] if len(te_bytes) >= 36 else []
    check("B1c_toneequal_72_byte_layout", len(te_bytes) == 72, str(len(te_bytes)))
    check("B1d_toneequal_ev_ramp",
          len(evs) == 9 and all(abs(a - b) < 1e-5 for a, b in
                                zip(evs, [-3.0, -2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0])), str(evs))
    check("B1e_toneequal_guided_defaults",
          len(te_bytes) == 72
          and abs(struct.unpack_from("<f", te_bytes, 36)[0] - 5.0) < 1e-6
          and abs(struct.unpack_from("<f", te_bytes, 40)[0] - 3.0) < 1e-6
          and abs(struct.unpack_from("<f", te_bytes, 44)[0] - 5.0) < 1e-6
          and abs(struct.unpack_from("<f", te_bytes, 52)[0] - 2.0) < 1e-6
          and abs(struct.unpack_from("<f", te_bytes, 56)[0] - 0.75) < 1e-6
          and struct.unpack_from("<iii", te_bytes, 60) == (4, 5, 1),
          str(te_bytes[36:72].hex()))
    check("B1f_toneequal_modversion_and_blendop",
          te_out.get("modversion") == 2 and len(te_out.get("blendop") or b"") == 420,
          f"modversion={te_out.get('modversion')} blendop={len(te_out.get('blendop') or b'')}")
    bad_warnings = [w.get("code") for w in (res(out[5]).get("warnings") or [])]
    check("B1g_undecodable_params_warn_loudly", "XMP_PARAMS_UNDECODABLE" in bad_warnings,
          str(bad_warnings))

    # -- B2: diffuse 60-byte layout + full agx round-trip ---------------------
    agx = {"op": "agx", "params": {
        "look_lift": 0.05, "look_slope": 1.2, "look_brightness": 0.95, "look_saturation": 1.15,
        "look_original_hue_mix_ratio": 0.45, "range_black_relative_ev": -9.5,
        "range_white_relative_ev": 7.25, "dynamic_range_scaling": 0.15,
        "curve_pivot_x": 0.55, "curve_pivot_y_linear_output": 0.2,
        "curve_contrast_around_pivot": 2.6, "curve_linear_ratio_below_pivot": 0.05,
        "curve_linear_ratio_above_pivot": 0.1, "curve_toe_power": 1.4,
        "curve_shoulder_power": 3.0, "curve_gamma": 2.1, "auto_gamma": False,
        "curve_target_display_black_ratio": 0.01, "curve_target_display_white_ratio": 0.98,
        "base_primaries": 1, "red_inset": 0.02, "red_rotation": 0.5,
        "master_outset_ratio": 1.02, "hdr_purity": 0.6}}
    diffuse = {"op": "diffuse", "params": {"iterations": 3, "sharpness": 0.4}}
    out, _ = studio_rpc(td / "store_b2", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b2", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "b2", "expect_head": "*", "actor": AGENT_A,
                    "ops": [diffuse, agx, {"op": "exposure", "params": {"exposure": 0.25}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "xmp.export",
         "params": {"doc": "b2", "path": str(td / "B2_a.xmp")}},
        {"jsonrpc": "2.0", "id": 4, "method": "xmp.import",
         "params": {"doc": "b2", "branch": "rt", "path": str(td / "B2_a.xmp")}},
        {"jsonrpc": "2.0", "id": 5, "method": "xmp.export",
         "params": {"doc": "b2", "branch": "rt", "path": str(td / "B2_b.xmp")}},
        {"jsonrpc": "2.0", "id": 6, "method": "grade.validate", "params": {"doc": "b2", "branch": "rt"}},
    ])
    a_rows = xmp_rows(td / "B2_a.xmp") if (td / "B2_a.xmp").exists() else {}
    b_rows = xmp_rows(td / "B2_b.xmp") if (td / "B2_b.xmp").exists() else {}
    d_a, d_b = a_rows.get(("diffuse", 0)) or {}, b_rows.get(("diffuse", 0)) or {}
    g_a, g_b = a_rows.get(("agx", 0)) or {}, b_rows.get(("agx", 0)) or {}
    check("B2a_diffuse_60_byte_layout",
          len(d_a.get("params") or b"") == 60
          and struct.unpack_from("<i", d_a["params"], 0)[0] == 3
          and abs(struct.unpack_from("<f", d_a["params"], 4)[0] - 0.4) < 1e-6,
          f"len={len(d_a.get('params') or b'')}")
    check("B2b_agx_blob_present", len(g_a.get("params") or b"") >= 128,
          f"len={len(g_a.get('params') or b'')}")
    check("B2c_diffuse_round_trip_identical", d_a.get("params") == d_b.get("params"),
          f"{len(d_a.get('params') or b'')} vs {len(d_b.get('params') or b'')}")
    check("B2d_agx_round_trip_identical", g_a.get("params") == g_b.get("params"),
          f"{len(g_a.get('params') or b'')} vs {len(g_b.get('params') or b'')}")
    check("B2e_agx_validate_lossless",
          bool(res(out[3]).get("commit")) and res(out[5]).get("xmp_lossless") is True,
          f"import={str(out[3].get('error'))[:160]} validate={str(out[5])[:200]}")
    # the agx values must survive at the documented offsets too, not just be copied
    agx_bytes = g_a.get("params") or b""
    check("B2f_agx_numeric_survives",
          len(agx_bytes) >= 112
          and abs(struct.unpack_from("<f", agx_bytes, 0)[0] - 0.05) < 1e-4
          and abs(struct.unpack_from("<f", agx_bytes, 20)[0] - (-9.5)) < 1e-4
          and abs(struct.unpack_from("<f", agx_bytes, 24)[0] - 7.25) < 1e-4
          and abs(struct.unpack_from("<f", agx_bytes, 84)[0] - 0.02) < 1e-4
          and abs(struct.unpack_from("<f", agx_bytes, 88)[0] - 0.5) < 1e-4,
          agx_bytes[:32].hex())

    # B2 (field report): `diffuse` advertises mask:true, so the blendop mask must
    # gate the diffusion itself. Two renders that differ ONLY in mask geometry must
    # not be pixel-identical; pre-fix both equalled the whole-frame diffusion.
    def diffuse_masked(cx):
        # Only declarable keys: the `diffuse` catalog entry publishes `iterations`
        # and `sharpness`; `radius` lives in the opaque params blob (offset 8) and
        # is imported from .xmp, but it is not a settable edit-spec field.
        return {"op": "diffuse",
                "params": {"iterations": 3, "sharpness": 0.4},
                "mask": {"space": "sensor", "shapes": [
                    {"type": "ellipse", "cx": cx, "cy": 0.5, "rx": 0.18, "ry": 0.3,
                     "feather": 0.05}]}}

    store_b2m = td / "store_b2_mask"
    out_l, _ = apply_and_render(store_b2m, "d", [diffuse_masked(0.25)],
                                td / "B2_mask_left.png", ident=70)
    out_r, _ = apply_and_render(store_b2m, "d", [diffuse_masked(0.75)],
                                td / "B2_mask_right.png", ident=70)
    px_l = res(out_l[2]).get("pixels_sha256") or ""
    px_r = res(out_r[2]).get("pixels_sha256") or ""
    check("B2g_diffuse_mask_is_consumed",
          bool(px_l) and bool(px_r) and px_l != px_r,
          f"{px_l[:16]} vs {px_r[:16]}")
    check("B2h_diffuse_mask_invalidates_cache",
          res(out_l[2]).get("graph_hash") != res(out_r[2]).get("graph_hash"),
          f"{str(res(out_l[2]).get('graph_hash'))[:16]} vs "
          f"{str(res(out_r[2]).get('graph_hash'))[:16]}")

    # B2 (cold-review blocker): an AI-only mask on `diffuse` (no drawn shapes,
    # no parametric mask) must still gate diffusion rather than silently
    # rendering full-frame.
    diffuse_unmasked = {"op": "diffuse", "params": {"iterations": 3, "sharpness": 0.4}}
    diffuse_ai_subj = {"op": "diffuse", "params": {"iterations": 3, "sharpness": 0.4},
                       "mask": {"ai": {"mode": "subject"}}}
    diffuse_ai_inv = {"op": "diffuse", "params": {"iterations": 3, "sharpness": 0.4},
                      "mask": {"ai": {"mode": "subject", "invert": True}}}
    out_df, _ = apply_and_render(store_b2m, "d", [diffuse_unmasked],
                                 td / "B2_diffuse_full.png", ident=71)
    out_da, _ = apply_and_render(store_b2m, "d", [diffuse_ai_subj],
                                 td / "B2_diffuse_ai.png", ident=72)
    out_di, _ = apply_and_render(store_b2m, "d", [diffuse_ai_inv],
                                 td / "B2_diffuse_ai_inv.png", ident=73)
    px_df = res(out_df[2]).get("pixels_sha256") or ""
    px_da = res(out_da[2]).get("pixels_sha256") or ""
    px_di = res(out_di[2]).get("pixels_sha256") or ""
    check("B2i_diffuse_ai_only_mask_is_consumed",
          bool(px_df) and bool(px_da) and bool(px_di)
          and px_da != px_df and px_da != px_di and px_di != px_df,
          f"full={px_df[:12]} ai={px_da[:12]} inv={px_di[:12]}")

    # -- B3: parametric-only mask blobs (blendif == 0) ------------------------
    out, _ = studio_rpc(td / "store_b3a", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b3", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "b3", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.2},
                             "mask": {"parametric": {"Jz": {"min": 0.0, "low": 0.1,
                                                            "high": 0.8, "max": 1.0}}}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "xmp.export",
         "params": {"doc": "b3", "path": str(td / "B3_a.xmp")}},
    ])
    b3_rows = xmp_rows(td / "B3_a.xmp") if (td / "B3_a.xmp").exists() else {}
    exp_row = b3_rows.get(("exposure", 0)) or {}
    blend = bytearray(exp_row.get("blendop") or b"")
    had_param = len(blend) == 420
    if had_param:
        struct.pack_into("<i", blend, 28, 0)   # darktable's "parametric channels only, no blendif"
    b3_in = write_xmp(td / "B3_zero.xmp", [{"op": "exposure", "modversion": 7, "inst": 0,
                                            "params": exp_row.get("params") or b"",
                                            "blendop": bytes(blend)}])
    out, _ = studio_rpc(td / "store_b3b", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b3", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "b3", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.0}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "xmp.import",
         "params": {"doc": "b3", "branch": "z", "path": str(b3_in)}},
        {"jsonrpc": "2.0", "id": 4, "method": "grade.validate", "params": {"doc": "b3", "branch": "z"}},
        {"jsonrpc": "2.0", "id": 5, "method": "xmp.export",
         "params": {"doc": "b3", "branch": "z", "path": str(td / "B3_out.xmp")}},
        {"jsonrpc": "2.0", "id": 6, "method": "doc.get", "params": {"doc": "b3", "branch": "z"}},
    ])
    check("B3a_parametric_blendif_zero_accepted", had_param and not out[2].get("error"),
          f"blob={len(exp_row.get('blendop') or b'')} err={str(out[2].get('error'))[:160]}")
    v3 = res(out[3])
    check("B3b_no_empty_parametric_mask_error",
          "EMPTY_PARAMETRIC_MASK" not in json.dumps(v3), str(v3)[:240])
    check("B3c_parametric_blendif_zero_round_trips",
          (xmp_rows(td / "B3_out.xmp").get(("exposure", 0)) or {}).get("blendop")
          and struct.unpack_from("<i",
                                 (xmp_rows(td / "B3_out.xmp")[("exposure", 0)])["blendop"], 28)[0] == 0,
          str(out[4].get("error"))[:160])
    mask3 = ((res(out[5]).get("graph") or {}).get("ops", {}).get("ops") or [{}])[-1].get("mask") or {}
    check("B3d_parametric_mask_reported", (mask3.get("parametric") or {}).get("blendif") == 0,
          str(mask3)[:200])

    # -- B4: multi-instance + opaque pass-through ----------------------------
    out, _ = studio_rpc(td / "store_b4", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b4", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "b4", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "toneequal", "instance": 0, "params": {"smoothing": 1.5}},
                            {"op": "toneequal", "instance": 1, "params": {"smoothing": 2.5}},
                            {"op": "exposure", "params": {"exposure": 0.15}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "grade.validate", "params": {"doc": "b4"}},
        {"jsonrpc": "2.0", "id": 4, "method": "xmp.export",
         "params": {"doc": "b4", "path": str(td / "B4_a.xmp")}},
    ])
    a_rows = xmp_rows(td / "B4_a.xmp") if (td / "B4_a.xmp").exists() else {}
    mi_ok = ([k for k in a_rows if k[0] == "toneequal"] == [("toneequal", 0), ("toneequal", 1)])
    check("B4a_multi_instance_exported_twice", mi_ok,
          str([k for k in a_rows if k[0] == "toneequal"]))
    check("B4b_multi_instance_distinct_params",
          mi_ok and a_rows[("toneequal", 0)]["params"] != a_rows[("toneequal", 1)]["params"],
          "the two instances share a params blob")
    check("B4c_multi_instance_validates_lossless", res(out[2]).get("xmp_lossless") is True,
          str(res(out[2]).get("lossy_constructs")))
    # Opaque pass-through: `highlights` has no parameterised IOP but the baseline
    # pipeline still executes it natively (preserved byte-for-byte, no false
    # "not executed" warning); `spots` has no native execution path at all, so it
    # is the row that must land in `not_executed_ops` and warn at render time.
    opaque_blob = bytes(range(32))
    b4_in = write_xmp(td / "B4_opaque.xmp", rows_as_list(a_rows, [
        {"op": "highlights", "modversion": 4, "inst": 0, "params": opaque_blob},
        {"op": "spots", "modversion": 2, "inst": 0, "params": bytes(range(64)) * 2}]))
    out, _ = studio_rpc(td / "store_b4b", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b4", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 11, "method": "grade.apply",
         "params": {"doc": "b4", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.0}}]}},
        {"jsonrpc": "2.0", "id": 2, "method": "xmp.import",
         "params": {"doc": "b4", "branch": "op", "path": str(b4_in)}},
        {"jsonrpc": "2.0", "id": 3, "method": "xmp.export",
         "params": {"doc": "b4", "branch": "op", "path": str(td / "B4_b.xmp")}},
        {"jsonrpc": "2.0", "id": 4, "method": "render",
         "params": {"doc": "b4", "branch": "op", "out_path": str(td / "B4.png"),
                    "output": {"format": "png", "width": 256}}},
        {"jsonrpc": "2.0", "id": 5, "method": "grade.validate", "params": {"doc": "b4", "branch": "op"}},
    ])
    b_rows = xmp_rows(td / "B4_b.xmp") if (td / "B4_b.xmp").exists() else {}
    warn_codes = [w.get("code") for w in (res(out[2]).get("warnings") or [])]
    check("B4d_opaque_import_warns",
          any(w in ("XMP_OPAQUE_PASSTHROUGH", "XMP_BASELINE_PASSTHROUGH") for w in warn_codes),
          str(warn_codes))
    check("B4e_opaque_row_preserved_bytewise",
          (b_rows.get(("highlights", 0)) or {}).get("params") == opaque_blob,
          str((b_rows.get(("highlights", 0)) or {}).get("params")))
    check("B4f_opaque_render_continues",
          bool(res(out[4]).get("pixels_sha256")) and "highlights#0" in (res(out[4]).get("opaque_ops") or []),
          f"{str(out[4].get('error'))[:160]} opaque={res(out[4]).get('opaque_ops')}")
    b4_render = res(out[4])
    b4_warns = b4_render.get("warnings") or []
    b4_not_exec = b4_render.get("not_executed_ops") or []
    check("B4g_opaque_render_warns",
          any(w.get("code") == "OPAQUE_PASSTHROUGH"
              and "spots#0" in (w.get("ops") or []) for w in b4_warns)
          and b4_not_exec == ["spots#0"],
          f"warnings={str(b4_warns)[:180]} not_executed={b4_not_exec}")
    # a genuinely unsupported *instance* of a supported op must be refused loudly
    lossy_in = write_xmp(td / "B4_lossy.xmp", [dict(exposure_seed),
                                               {"op": "denoiseprofile", "modversion": 12, "inst": 1,
                                                "params": (a_rows.get(("toneequal", 0)) or {})
                                                .get("params") or bytes(20)}])
    out, _ = studio_rpc(td / "store_b4c", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b4", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 11, "method": "grade.apply",
         "params": {"doc": "b4", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.0}}]}},
        {"jsonrpc": "2.0", "id": 2, "method": "xmp.import",
         "params": {"doc": "b4", "branch": "lossy", "path": str(lossy_in)}},
        {"jsonrpc": "2.0", "id": 3, "method": "grade.validate", "params": {"doc": "b4", "branch": "lossy"}},
        {"jsonrpc": "2.0", "id": 4, "method": "xmp.export",
         "params": {"doc": "b4", "branch": "lossy", "path": str(td / "B4_lossy_out.xmp")}},
        {"jsonrpc": "2.0", "id": 5, "method": "xmp.export",
         "params": {"doc": "b4", "branch": "lossy", "path": str(td / "B4_lossy_ok.xmp"),
                    "allow_lossy": True}},
    ])
    lv = res(out[3])
    check("B4h_unsupported_instance_reported",
          lv.get("xmp_lossless") is False
          and any("denoiseprofile#1" in c for c in (lv.get("lossy_constructs") or [])),
          str(lv.get("lossy_constructs")))
    check("B4i_unsupported_instance_export_refused",
          err_type(out[4]) == "XMP_LOSSY_EXPORT" and not (td / "B4_lossy_out.xmp").exists(),
          f"{err_type(out[4])} exists={(td / 'B4_lossy_out.xmp').exists()}")
    check("B4j_allow_lossy_export_succeeds", (td / "B4_lossy_ok.xmp").exists(),
          str(out[5].get("error"))[:200])

    # -- B5: EXIF/ICC embedding + real ROI crop ------------------------------
    out, _ = studio_rpc(td / "store_b5", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b5", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "b5", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.2}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "render",
         "params": {"doc": "b5", "out_path": str(td / "B5_full.png"),
                    "output": {"format": "png", "bit_depth": 16, "color_space": "display-p3"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "render",
         "params": {"doc": "b5", "out_path": str(td / "B5_roi.png"),
                    "output": {"format": "png", "bit_depth": 8, "roi": [0.1, 0.2, 0.6, 0.8]}}},
        {"jsonrpc": "2.0", "id": 5, "method": "render",
         "params": {"doc": "b5", "out_path": str(td / "B5.jpg"),
                    "output": {"format": "jpeg", "quality": 90}}},
        {"jsonrpc": "2.0", "id": 6, "method": "render",
         "params": {"doc": "b5", "out_path": str(td / "B5_plain.png"),
                    "output": {"format": "png", "bit_depth": 8}}},
        {"jsonrpc": "2.0", "id": 7, "method": "doc.inspect", "params": {"doc": "b5"}},
    ])
    full, roi, jpg, plain = res(out[2]), res(out[3]), res(out[4]), res(out[5])
    exif_model = str((res(out[6]).get("exif") or {}).get("model") or "")
    full_bytes = (td / "B5_full.png").read_bytes() if (td / "B5_full.png").exists() else b""
    roi_bytes = (td / "B5_roi.png").read_bytes() if (td / "B5_roi.png").exists() else b""
    jpg_bytes = (td / "B5.jpg").read_bytes() if (td / "B5.jpg").exists() else b""
    check("B5a_p3_icc_embedded",
          full.get("icc", {}).get("embedded") is True
          and full.get("icc", {}).get("color_space") == "display-p3" and b"iCCP" in full_bytes,
          f"icc={full.get('icc')} iCCP={b'iCCP' in full_bytes}")
    check("B5b_png_exif_embedded",
          b"eXIf" in full_bytes and b"Blazingtable" in full_bytes, str(len(full_bytes)))
    check("B5c_png_exif_carries_camera",
          bool(exif_model) and exif_model.encode() in full_bytes,
          f"model={exif_model!r}")
    check("B5d_jpeg_exif_embedded", b"Exif" in jpg_bytes and not b"iCCP" in jpg_bytes,
          str(len(jpg_bytes)))
    check("B5e_roi_crops_geometry",
          roi.get("roi", {}).get("applied") is True
          and 0 < roi.get("width", 0) < full.get("width", 0)
          and 0 < roi.get("height", 0) < full.get("height", 0)
          and abs(roi.get("width", 0) / max(1, full.get("width", 1)) - 0.5) < 0.02,
          f"{roi.get('width')}x{roi.get('height')} roi={roi.get('roi')} full={full.get('width')}x{full.get('height')}")
    check("B5f_roi_changes_pixels", roi.get("pixels_sha256") != full.get("pixels_sha256"),
          "ROI render returned full-frame pixels")
    check("B5g_roi_png_valid", roi_bytes.startswith(b"\x89PNG") and len(roi_bytes) < len(full_bytes),
          f"{len(roi_bytes)} vs {len(full_bytes)}")
    check("B5h_container_only_changes_file",
          jpg.get("pixels_sha256") == plain.get("pixels_sha256")
          and jpg.get("file_sha256") != plain.get("file_sha256"),
          f"px {str(jpg.get('pixels_sha256'))[:12]} vs {str(plain.get('pixels_sha256'))[:12]}")

    # -- B6: bounded cache under pressure (metal + unified memory) ------------
    lru = verbs.get("lru") or {}
    srcs = synthetic_set(td, 8)
    bounded, _ = studio_rpc(td / "store_b6a", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": f"d{i}", "path": str(p)}}
        for i, p in enumerate(srcs)] + [
        {"jsonrpc": "2.0", "id": 100, "method": "render",
         "params": {"doc": f"d{i}", "out_path": str(td / f"b6_{i}.png"),
                    "output": {"format": "png", "width": 96}}} for i in range(len(srcs))] + [
        {"jsonrpc": "2.0", "id": 200, "method": "studio.status", "params": {}},
    ], extra=("--max-cached-sources", 2))
    unbounded, _ = studio_rpc(td / "store_b6b", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": f"d{i}", "path": str(p)}}
        for i, p in enumerate(srcs)] + [
        {"jsonrpc": "2.0", "id": 100, "method": "render",
         "params": {"doc": f"d{i}", "out_path": str(td / f"b6u_{i}.png"),
                    "output": {"format": "png", "width": 96}}} for i in range(len(srcs))] + [
        {"jsonrpc": "2.0", "id": 200, "method": "studio.status", "params": {}},
    ], extra=("--max-cached-sources", 0))
    by_b = {o.get("id"): o for o in bounded}
    by_u = {o.get("id"): o for o in unbounded}
    st_b, st_u = res(by_b[200]), res(by_u[200])
    check("B6a_bounded_cache_sources", int(st_b.get("cached_sources") or 0) <= 2
          and int(st_u.get("cached_sources") or 0) == len(srcs),
          f"bounded={st_b.get('cached_sources')} unbounded={st_u.get('cached_sources')}")
    check("B6b_bounded_cache_bytes",
          int(st_b.get("cache_bytes") or 0) < int(st_u.get("cache_bytes") or 0),
          f"{st_b.get('cache_bytes')} vs {st_u.get('cache_bytes')}")
    check("B6c_bounded_metal_footprint",
          int(st_b.get("metal_allocated_bytes") or 0) <= int(st_u.get("metal_allocated_bytes") or 0),
          f"{st_b.get('metal_allocated_bytes')} vs {st_u.get('metal_allocated_bytes')}")
    check("B6d_eviction_pressure_counted", int(st_b.get("cache_evictions") or 0) >= len(srcs) - 2,
          str(st_b.get("cache_evictions")))
    check("B6e_lru_run_bounded", lru.get("cached_max", 99) <= 4 and lru.get("evictions", 0) > 0
          and lru.get("open_docs") == 8,
          str(lru))

    # -- B7: opaque `spots` rows render, warn, round-trip --------------------
    spots_blob = bytes(range(64)) * 2
    b7_in = write_xmp(td / "B7_spots.xmp", [
        exposure_seed,
        {"op": "spots", "modversion": 2, "inst": 0, "params": spots_blob},
    ])
    out, _ = studio_rpc(td / "store_b7", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "b7", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
         "params": {"doc": "b7", "expect_head": "*", "actor": AGENT_A,
                    "ops": [{"op": "exposure", "params": {"exposure": 0.0}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "xmp.import",
         "params": {"doc": "b7", "branch": "sp", "path": str(b7_in)}},
        {"jsonrpc": "2.0", "id": 4, "method": "render",
         "params": {"doc": "b7", "branch": "sp", "out_path": str(td / "B7.png"),
                    "output": {"format": "png", "width": 256}}},
        {"jsonrpc": "2.0", "id": 5, "method": "xmp.export",
         "params": {"doc": "b7", "branch": "sp", "path": str(td / "B7_out.xmp")}},
        {"jsonrpc": "2.0", "id": 6, "method": "grade.validate", "params": {"doc": "b7", "branch": "sp"}},
    ])
    w7 = [w.get("code") for w in (res(out[2]).get("warnings") or [])]
    check("B7a_spots_opaque_warning", "XMP_OPAQUE_PASSTHROUGH" in w7, str(w7))
    check("B7b_spots_render_succeeds",
          bool(res(out[3]).get("pixels_sha256")) and (td / "B7.png").exists(),
          str(out[3].get("error"))[:200])
    check("B7c_spots_reported_as_opaque", "spots#0" in (res(out[3]).get("opaque_ops") or []),
          str(res(out[3]).get("opaque_ops")))
    check("B7d_spots_export_lossless",
          (xmp_rows(td / "B7_out.xmp").get(("spots", 0)) or {}).get("params") == spots_blob
          if (td / "B7_out.xmp").exists() else False,
          str(out[4].get("error"))[:200])
    check("B7e_spots_validate_lossless", res(out[5]).get("xmp_lossless") is True, str(res(out[5]))[:240])

# ---------------------------------------------------------------------------
# Section 7 - 100-RAW bounded-memory stress over the read-only corpus
# ---------------------------------------------------------------------------
def section_stress_corpus(td):
    print("\n--- Section 7: 100-RAW bounded-memory stress (read-only corpus) ---")
    if not CORPUS.is_dir():
        skip("S7_all", f"no corpus at bench/corpus/sony-a7ii-random-100 under {ROOT}")
        return
    raws = [p for p in sorted(CORPUS.rglob("*"))
            if p.is_file() and p.suffix.lower() in RAW_EXT]
    if len(raws) < 20:
        skip("S7_all", f"only {len(raws)} RAW(s) in the corpus, need >= 20")
        return
    sample = raws[:20]
    before = corpus_listing(CORPUS)
    print(f"      corpus: {len(raws)} RAW(s), stress sample: {len(sample)}")

    # one-source baseline for the byte budget
    out, _ = studio_rpc(td / "store_s7_base", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "s", "path": str(sample[0])}},
        {"jsonrpc": "2.0", "id": 2, "method": "render",
         "params": {"doc": "s", "out_path": str(td / "s7_base.png"),
                    "output": {"format": "png", "width": 256}}},
        {"jsonrpc": "2.0", "id": 3, "method": "studio.status", "params": {}},
    ], timeout=1800)
    single_bytes = int(res(out[2]).get("cache_bytes") or 0)
    check("S7_0_single_source_baseline", single_bytes > 0, str(res(out[2]))[:200])

    def stress(store, cap, prefix):
        reqs, i, sids = [], 0, []

        def add(method, params):
            nonlocal i
            i += 1
            reqs.append({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
            return i

        first = None
        for k, p in enumerate(sample):
            add("doc.open", {"doc": f"d{k}", "path": str(p)})
            add("grade.apply", {"doc": f"d{k}", "expect_head": "*", "actor": AGENT_A,
                                "ops": [{"op": "exposure", "params": {"exposure": 0.1}}]})
            rid = add("render", {"doc": f"d{k}", "out_path": str(td / f"{prefix}{k}.png"),
                                 "output": {"format": "png", "width": 128}})
            if k == 0:
                first = rid
            sids.append(add("studio.status", {}))
        again = add("render", {"doc": "d0", "out_path": str(td / f"{prefix}again.png"),
                               "output": {"format": "png", "width": 128}})
        sids.append(add("studio.status", {}))
        out, _ = studio_rpc(td / store, reqs, timeout=5400,
                            extra=("--max-cached-sources", cap))
        framing_ok(f"S7_{prefix}_framing", out, reqs)
        by = {o.get("id"): o for o in out}
        statuses = [res(by[s]) for s in sids]
        return {
            "first_px": res(by[first]).get("pixels_sha256"),
            "again_px": res(by[again]).get("pixels_sha256"),
            "first_docs": res(by[first]).get("decode_count"),
            "again_docs": res(by[again]).get("decode_count"),
            "cached": [int(s.get("cached_sources") or 0) for s in statuses],
            "bytes": [int(s.get("cache_bytes") or 0) for s in statuses],
            "metal": [int(s.get("metal_allocated_bytes") or 0) for s in statuses],
            "evictions": int(statuses[-1].get("cache_evictions") or 0),
            "open_docs": int(statuses[-1].get("open_docs") or 0),
            "elapsed_s": round(float(statuses[-1].get("elapsed_ms") or 0) / 1000.0, 2),
            "decodes": int(statuses[-1].get("decode_count") or 0),
        }

    bounded = stress("store_s7_bounded", 4, "bounded_")
    check("S7_1a_bounded_cached_sources", max(bounded["cached"]) <= 4, str(bounded["cached"]))
    check("S7_1b_bounded_cache_bytes",
          max(bounded["bytes"]) <= 4 * max(single_bytes, 60 * 1024 * 1024) and max(bounded["bytes"]) > 0,
          f"max={max(bounded['bytes'])} 1-raw={single_bytes}")
    check("S7_1c_evictions_occurred", bounded["evictions"] >= len(sample) - 4,
          f"evictions={bounded['evictions']} docs={len(sample)}")
    check("S7_1d_docs_retained_while_pixels_evict", bounded["open_docs"] == len(sample),
          f"open_docs={bounded['open_docs']} cached={max(bounded['cached'])}")
    check("S7_1e_render_identical_after_eviction",
          bool(bounded["first_px"]) and bounded["first_px"] == bounded["again_px"],
          f"{str(bounded['first_px'])[:12]} vs {str(bounded['again_px'])[:12]}")
    check("S7_1f_redecode_after_eviction",
          bounded["first_docs"] is not None and bounded["again_docs"] is not None
          and bounded["again_docs"] > bounded["first_docs"],
          f"{bounded['first_docs']} -> {bounded['again_docs']}")

    unbounded = stress("store_s7_unbounded", 0, "unbounded_")
    check("S7_2a_unbounded_keeps_every_source", max(unbounded["cached"]) == len(sample),
          str(unbounded["cached"]))
    check("S7_2b_unbounded_never_evicts", unbounded["evictions"] == 0, str(unbounded["evictions"]))
    check("S7_2c_bounded_memory_wins",
          max(bounded["bytes"]) * 3 < max(unbounded["bytes"])
          and max(bounded["metal"]) < max(unbounded["metal"]),
          f"cache {max(bounded['bytes'])} vs {max(unbounded['bytes'])}, "
          f"metal {max(bounded['metal'])} vs {max(unbounded['metal'])}")
    check("S7_2d_bounded_not_slower", bounded["elapsed_s"] <= unbounded["elapsed_s"] * 2.5 + 5,
          f"bounded={bounded['elapsed_s']}s unbounded={unbounded['elapsed_s']}s")
    print(f"      bounded: cached<=4, peak {max(bounded['bytes']) / 2**20:.1f} MiB, "
          f"{bounded['evictions']} evictions, {bounded['elapsed_s']}s")
    print(f"      unbounded: cached={max(unbounded['cached'])}, peak "
          f"{max(unbounded['bytes']) / 2**20:.1f} MiB, {unbounded['elapsed_s']}s")

    # --cache-mb: a hard byte budget must evict well below the doc count
    budget, _ = studio_rpc(td / "store_s7_budget", [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": f"c{i}", "path": str(p)}}
        for i, p in enumerate(sample[:6])] + [
        {"jsonrpc": "2.0", "id": 10 + i, "method": "render",
         "params": {"doc": f"c{i}", "out_path": str(td / f"budget_{i}.png"),
                    "output": {"format": "png", "width": 128}}} for i in range(6)] + [
        {"jsonrpc": "2.0", "id": 30, "method": "studio.status", "params": {}},
    ], timeout=1800, extra=("--max-cached-sources", 0, "--cache-mb", 8))
    st = res({o.get("id"): o for o in budget}[30])
    check("S7_2e_cache_mb_budget_enforced",
          int(st.get("cache_mb") or 0) == 8 and int(st.get("cached_sources") or 0) <= 1
          and int(st.get("cache_evictions") or 0) >= 5, str(st)[:240])

    # full-directory cull: every image scored, nothing written
    out, _ = studio_rpc(td / "store_s7_cull", [
        {"jsonrpc": "2.0", "id": 1, "method": "shoot.cull",
         "params": {"path": str(CORPUS), "limit": 0}},
    ], timeout=5400)
    cull = res(out[0])
    items = cull.get("items") or []
    check("S7_3a_cull_scores_whole_directory", len(items) == len(raws),
          f"{len(items)} items for {len(raws)} RAW(s)")
    check("S7_3b_cull_summary_consistent",
          sum(int(v or 0) for v in (cull.get("summary") or {}).values() if isinstance(v, int)) == len(items),
          str(cull.get("summary")))
    check("S7_3c_cull_read_only", cull.get("read_only") is True, str(cull.get("read_only")))
    check("S7_3d_cull_reports_per_image_timing",
          float(cull.get("ms_per_image") or 0) > 0 and float(cull.get("total_ms") or 0) > 0,
          f"total={cull.get('total_ms')} per_image={cull.get('ms_per_image')}")
    check("S7_3e_cull_items_unique", len({i.get("path") for i in items}) == len(items),
          f"{len({i.get('path') for i in items})} unique of {len(items)}")

    check("S7_5_corpus_unmodified", corpus_listing(CORPUS) == before,
          f"{len(before)} files snapshotted")
    stray = [p for p in CORPUS.rglob("*")
             if p.is_file() and p.suffix.lower() in {".xmp", ".png", ".jpg", ".jpeg"}]
    check("S7_6_no_sidecar_artifacts", not stray, str(stray[:4]))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def section_blob_and_close(td, raw):
    xmp = td / "layout.xmp"
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "doc.open", "params": {"doc": "layout", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 2, "method": "grade.apply", "params": {
            "doc": "layout", "expect_head": "*", "actor": {"kind": "agent", "id": "test", "model": "test"},
            "ops": [{"op": "toneequal", "params": {"smoothing": 2.0, "exposure_boost": 0.75}},
                    {"op": "diffuse", "params": {"iterations": 3, "sharpness": 0.4}}]}},
        {"jsonrpc": "2.0", "id": 3, "method": "xmp.export", "params": {"doc": "layout", "path": str(xmp)}},
        {"jsonrpc": "2.0", "id": 4, "method": "doc.close", "params": {"doc": "layout"}},
        {"jsonrpc": "2.0", "id": 5, "method": "studio.status", "params": {}},
        {"jsonrpc": "2.0", "id": 6, "method": "doc.open", "params": {"doc": "layout", "path": str(raw)}},
        {"jsonrpc": "2.0", "id": 7, "method": "ledger.verify", "params": {"doc": "layout"}},
    ]
    out, err = studio_rpc(td / "layout_store", reqs)
    check("S4_export_layout", xmp.exists(), "" if xmp.exists() else err or str(out))
    if xmp.exists():
        ns = "{http://darktable.sf.net/}"
        blobs = {}
        for node in ET.parse(xmp).iter():
            op = node.get(ns + "operation")
            value = node.get(ns + "params", "")
            if op and value:
                blobs[op] = zlib.decompress(base64.b64decode(value[4:])) if value.startswith("gz") else bytes.fromhex(value)
        tone = blobs.get("toneequal", b"")
        diffuse = blobs.get("diffuse", b"")
        check("S4_toneequal_layout", len(tone) == 72 and
              struct.unpack_from("<f", tone, 36)[0] == 5.0 and
              struct.unpack_from("<f", tone, 40)[0] == 2.0 and
              struct.unpack_from("<f", tone, 48)[0] == 0.0 and
              struct.unpack_from("<f", tone, 52)[0] == 0.0 and
              struct.unpack_from("<f", tone, 56)[0] == 0.75 and
              struct.unpack_from("<iii", tone, 60) == (4, 5, 1), str(len(tone)))
        check("S4_diffuse_layout", len(diffuse) == 60 and
              struct.unpack_from("<i", diffuse, 0)[0] == 3 and
              abs(struct.unpack_from("<f", diffuse, 4)[0] - 0.4) < 1e-6, str(len(diffuse)))
    check("S4_close_releases_cache", len(out) == 7 and res(out[3]).get("closed") is True and
          res(out[4]).get("cached_sources") == 0 and res(out[4]).get("cache_bytes") == 0, str(out[3:5]))
    check("S4_reopen_redecodes", len(out) == 7 and res(out[5]).get("decode_count") == 2 and
          not out[6].get("error"), str(out[5:]))


def pick_raw(td):
    """Real corpus RAWs when available (read-only), else a synthetic DNG."""
    found = []
    if CORPUS.is_dir():
        for p in sorted(CORPUS.rglob("*")):
            if p.is_file() and p.suffix.lower() in RAW_EXT:
                found.append(p)
    if found:
        print(f"source: {len(found)} corpus RAW(s) under bench/corpus (read-only)")
        return found[:3], "corpus"
    dng = td / "parity_torture.dng"
    r = run([GEN, dng, "640", "480"])
    check("S0_0_synthetic_raw", r.returncode == 0 and dng.exists(), r.stderr[-300:])
    print("source: bench/corpus is empty -> synthetic torture DNG in the temp dir")
    return [dng], "synthetic"


def main():
    for binary in (STUDIO, CLI, GEN):
        if not binary.exists():
            print(f"FAIL missing binary {binary} (run `make build`)")
            return 1

    before = corpus_listing()
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        cli_ops, studio_ops = section_schema() or ({}, {})
        if not cli_ops:
            print("\nFAIL: no engine catalog published by the CLI")
            return 1

        RAWS, source_kind = pick_raw(td)
        RAW_IN_USE.extend(RAWS)
        section_blob_and_close(td, RAWS[0])
        section_op_coverage(td / "store_cov", RAWS[0], cli_ops)
        section_render_matrix(td)
        section_raster_ai_masks(td)
        section_studio_note(td)
        verbs = section_agent_verbs(td)
        section_pilot_regressions(td, verbs)
        section_stress_corpus(td)

    after = corpus_listing()
    check("S9_0_corpus_untouched", before == after,
          f"{len(before)} files before, {len(after)} after")
    clean = [p for p in (ROOT / "bench" / "corpus").rglob("*")
             if p.is_file() and p.suffix.lower() in RAW_EXT | {".xmp", ".png", ".jpg"}]
    check("S9_1_no_artifacts_in_corpus", not clean, str(clean[:4]))

    print()
    if fail:
        print(f"FAILED {len(fail)} check(s):")
        for n, d in fail:
            print(f"  - {n}: {d}")
        return 1
    print(f"ALL MCP FULL-ENGINE PARITY CHECKS PASSED ({len(skips)} skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
