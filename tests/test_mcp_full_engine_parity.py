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
CORPUS = ROOT / "bench" / "corpus" / "sony-a7ii-random-100"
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


def studio_rpc(store, reqs, timeout=900):
    body = "\n".join(json.dumps(r) for r in reqs)
    r = run([STUDIO, "--store", store, "--rpc-file", "-"], timeout=timeout, stdin=body)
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


def corpus_listing():
    """Snapshot of bench/corpus so the run can prove it wrote nothing there."""
    out = {}
    if not CORPUS.is_dir():
        return out
    for p in sorted(CORPUS.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p)] = (st.st_size, st.st_mtime_ns)
    return out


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
    # A raster mask needs a raster image; use a render from the matrix as the source.
    raster_src = td / "color_tone.png"
    if not raster_src.exists():
        skip("S3b_raster_mask", "no PNG available to use as a raster mask source")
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
        if len(RAWS) > 1:
            print(f"note: {len(RAWS) - 1} additional corpus RAW(s) available but unused "
                  f"for runtime reasons")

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
