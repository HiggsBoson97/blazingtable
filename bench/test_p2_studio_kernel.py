#!/usr/bin/env python3
"""Stage 2 — Agent kernel, C ABI & single-binary surface proofs.

Proves, end to end and on real Metal:
  1. One decoded RAW per unique source (decode_count == 1, identical cfa_ptr)
     shared across documents, branches and engines — Bayer and X-Trans.
  2. Bit-identical pixels across every entry point (`agent --rpc`,
     `agent --rpc` newline-delimited, cold `blazingtable render`) and across a
     repeated render in the same kernel.
  3. ViewOptions (EDR / zebras / soft-proof) never change grade, render_key,
     pixels or the encoded file.
  4. AI Edit Ledger provenance + expect_head CAS (REVISION_CONFLICT) + undo/redo.
  5. .btgrade round-trip and GRADE_UNSUPPORTED_CONSTRUCT refusal (no silent loss).
  6. `make audit` clean on the single `build/blazingtable` + app (0 forbidden libs).
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "build"
STUDIO = B / "blazingtable"
CLI = B / "blazingtable"
GEN = B / "gen_torture_dng"

fail = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fail.append((name, detail))


def run(cmd, timeout=180, stdin=None):
    return subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                          timeout=timeout, input=stdin)


def rpc(store, method, params=None, ident=1, doc=None):
    req = {"jsonrpc": "2.0", "id": ident, "method": method}
    p = dict(params or {})
    if doc is not None:
        p["doc"] = doc
    if p:
        req["params"] = p
    r = run([STUDIO, "agent", "--store", store, "--rpc", json.dumps(req)])
    out = (r.stdout or "").strip().splitlines()
    if not out:
        return {}, r.stderr
    try:
        return json.loads(out[-1]), r.stderr
    except json.JSONDecodeError:
        return {}, (r.stderr + r.stdout)[-400:]


def rpc_seq(store, reqs, timeout=300):
    body = "\n".join(json.dumps(r) for r in reqs)
    r = run([STUDIO, "agent", "--store", store, "--rpc-file", "-"], timeout=timeout, stdin=body)
    out = []
    for line in (r.stdout or "").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out, r.stderr


def describe():
    """The kernel descriptor: identity + the generated method catalogue."""
    r = run([STUDIO, "agent", "--describe"])
    try:
        return json.loads(r.stdout or "{}"), r.stderr
    except json.JSONDecodeError:
        return {}, (r.stderr + r.stdout)[-400:]


def res(resp):
    return resp.get("result", {})


def err_type(resp):
    e = resp.get("error")
    if not e:
        return ""
    return (e.get("data") or {}).get("type", "")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def png_pixels(path):
    """Decodes an 8/16-bit RGB PNG to (w, h, bit_depth, raw pixel bytes)."""
    b = Path(path).read_bytes()
    pos, dat = 8, b""
    w = h = bd = 0
    while pos < len(b):
        n = struct.unpack(">I", b[pos:pos + 4])[0]
        typ = b[pos + 4:pos + 8]
        d = b[pos + 8:pos + 8 + n]
        pos += 12 + n
        if typ == b"IHDR":
            w, h, bd = struct.unpack(">IIB", d[:9])
        elif typ == b"IDAT":
            dat += d
    raw = zlib.decompress(dat)
    ch = 3
    bpp = 2 if bd == 16 else 1
    stride = w * ch * bpp
    rows, prev, off = [], bytearray(stride), 0
    for _ in range(h):
        filt = raw[off]
        off += 1
        cur = bytearray(raw[off:off + stride])
        off += stride
        for i in range(stride):
            a = cur[i - ch * bpp] if i >= ch * bpp else 0
            up = prev[i]
            ul = prev[i - ch * bpp] if i >= ch * bpp else 0
            if filt == 1:
                cur[i] = (cur[i] + a) & 255
            elif filt == 2:
                cur[i] = (cur[i] + up) & 255
            elif filt == 3:
                cur[i] = (cur[i] + ((a + up) // 2)) & 255
            elif filt == 4:
                p = a + up - ul
                pa, pb, pc = abs(p - a), abs(p - up), abs(p - ul)
                pr = a if pa <= pb and pa <= pc else (up if pb <= pc else ul)
                cur[i] = (cur[i] + pr) & 255
        rows.append(bytes(cur))
        prev = cur
    return w, h, bd, b"".join(rows)


EXPOSURE = [{"op": "exposure", "params": {"exposure": 0.5}}]
GRADE_A = [
    {"op": "temperature", "params": {"red": 1.0, "green": 1.0, "blue": 1.0}},
    {"op": "exposure", "params": {"exposure": 0.75}},
]
GRADE_B = [
    {"op": "temperature", "params": {"red": 1.35, "green": 1.0, "blue": 0.8}},
    {"op": "exposure", "params": {"exposure": -0.4}},
]


def main():
    for x in (STUDIO, CLI, GEN):
        if not x.exists():
            print(f"missing build product: {x}")
            return 2

    td = Path(tempfile.mkdtemp(prefix="bt_p2_studio_"))
    try:
        dng = td / "bayer.dng"
        r = run([GEN, dng, 640, 480])
        check("P2_0a_bayer_dng", r.returncode == 0 and dng.exists(), r.stderr[-160:])
        xt = td / "xtrans.dng"
        r = run([GEN, xt, 780, 540, "xtrans"])
        check("P2_0b_xtrans_dng", r.returncode == 0 and xt.exists(), r.stderr[-160:])

        # ---------------------------------------------------------------
        # 1. Shared decode: one load_raw_zero_copy per unique source
        # ---------------------------------------------------------------
        st1 = td / "store1"
        out1, stderr1 = rpc_seq(st1, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "doc.open",
             "params": {"doc": "d2", "path": str(dng)}},  # same source, new doc
            {"jsonrpc": "2.0", "id": 3, "method": "branch.create",
             "params": {"doc": "d1", "name": "lookA"}},
            {"jsonrpc": "2.0", "id": 4, "method": "studio.status"},
        ])
        check("P2_1a_open_two_docs_one_source", len(out1) == 4, stderr1[-200:])
        d1 = res(out1[0])
        d2 = res(out1[1])
        st = res(out1[3])
        check("P2_1b_shared_decode_count", st.get("decode_count") == 1,
              f"decode_count={st.get('decode_count')}")
        check("P2_1c_identical_cfa_ptr", d1.get("cfa_ptr") == d2.get("cfa_ptr") != "",
              f"{d1.get('cfa_ptr')} vs {d2.get('cfa_ptr')}")
        check("P2_1d_identical_source_hash", d1.get("source_hash") == d2.get("source_hash"))

        # Same doc, both branches, plus a render on each: still ONE decode.
        out2, err2 = rpc_seq(st1, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "branch": "main", "expect_head": "*", "ops": GRADE_A,
                        "actor": {"kind": "human", "id": "u"}, "message": "A"}},
            {"jsonrpc": "2.0", "id": 3, "method": "branch.create",
             "params": {"doc": "d1", "name": "lookB", "from": "main"}},
            {"jsonrpc": "2.0", "id": 4, "method": "grade.apply",
             "params": {"doc": "d1", "branch": "lookB", "expect_head": "*", "ops": GRADE_B,
                        "actor": {"kind": "agent", "id": "a", "model": "claude-sonnet"},
                        "message": "B"}},
            {"jsonrpc": "2.0", "id": 5, "method": "render",
             "params": {"doc": "d1", "branch": "main", "cache_only": True}},
            {"jsonrpc": "2.0", "id": 6, "method": "render",
             "params": {"doc": "d1", "branch": "lookB", "cache_only": True}},
        ])
        r_main, r_b = res(out2[4]), res(out2[5])
        check("P2_1e_two_branches_one_decode",
              r_main.get("decode_count") == 1 and r_b.get("decode_count") == 1,
              f"{r_main.get('decode_count')} / {r_b.get('decode_count')}")
        # cfa_ptr addresses are per-kernel-session: compare inside one session.
        check("P2_1f_branch_render_uses_shared_cfa",
              r_main.get("cfa_ptr") == r_b.get("cfa_ptr") == res(out2[0]).get("cfa_ptr") != "",
              f"{r_main.get('cfa_ptr')} / {r_b.get('cfa_ptr')}")
        check("P2_1g_branches_differ", r_main.get("pixels_sha256") != r_b.get("pixels_sha256"))

        # X-Trans shares the same one decode rule.
        out3, err3 = rpc_seq(td / "store_xt", [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "x1", "path": str(xt)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "x1", "expect_head": "*", "ops": EXPOSURE,
                        "actor": {"kind": "human", "id": "u"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "render",
             "params": {"doc": "x1", "cache_only": True}},
        ])
        x1, rx = res(out3[0]), res(out3[2])
        check("P2_1h_xtrans_single_decode",
              x1.get("decode_count") == 1 and rx.get("decode_count") == 1,
              err3[-160:])
        check("P2_1i_xtrans_cfa_stable", rx.get("cfa_ptr") == x1.get("cfa_ptr"))
        check("P2_1j_xtrans_no_nan", (rx.get("audit") or {}).get("nan_count") == 0,
              str(rx.get("audit")))

        # ---------------------------------------------------------------
        # 2. Bit-identical pixels: agent --rpc, agent stream, cold render
        # ---------------------------------------------------------------
        st2 = td / "store2"
        png_rpc = td / "rpc.png"
        out4, err4 = rpc_seq(st2, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*", "ops": GRADE_A,
                        "actor": {"kind": "human", "id": "u"}, "message": "A"}},
            {"jsonrpc": "2.0", "id": 3, "method": "render",
             "params": {"doc": "d1", "branch": "main", "out_path": str(png_rpc),
                        "output": {"bit_depth": 16, "format": "png"}}},
        ])
        rrpc = res(out4[2])
        check("P2_2a_rpc_render", bool(rrpc.get("pixels_sha256")), err4[-200:] or str(rrpc)[:200])
        w_rpc, h_rpc, bd_rpc, px_rpc = png_pixels(png_rpc)
        check("P2_2b_rpc_geometry", (w_rpc, h_rpc) == (rrpc.get("width"), rrpc.get("height")),
              f"{w_rpc}x{h_rpc} vs {rrpc.get('width')}x{rrpc.get('height')}")

        # Agent descriptor: one generated method catalogue, no second protocol.
        dj, derr = describe()
        methods = {m.get("method") for m in dj.get("methods", [])}
        need = {"doc.open", "grade.apply", "render", "branch.create", "grade.export",
                "ledger.verify", "render.compare"}
        check("P2_2c_agent_describe_kernel",
              dj.get("kernel") == "blazingtable-agent" and
              dj.get("schema_source") == "blazingtable schema ops",
              (derr[-200:] or str(dj)[:200]))
        check("P2_2d_agent_method_catalogue", need.issubset(methods) and len(methods) >= 20,
              f"{len(methods)} methods, missing={sorted(need - methods)}")
        check("P2_2e_agent_field_contract", bool(dj.get("methods")) and all(
            isinstance(m.get("fields"), dict) and m.get("description") and
            set(m.get("required", [])) <= set(m.get("fields", {}))
            for m in dj.get("methods", [])),
              str([m.get("method") for m in dj.get("methods", [])
                   if set(m.get("required", [])) - set(m.get("fields", {}))])[:200])
        check("P2_2f_agent_op_catalog_matches_schema",
              dj.get("op_count") == len(json.loads(
                  run([CLI, "schema", "ops"]).stdout)),
              f"describe={dj.get('op_count')} schema_ops={len(json.loads(run([CLI, 'schema', 'ops']).stdout))}")

        # Streaming surface: one process, newline-delimited requests, one kernel
        # session -> byte-identical pixels to the single-shot --rpc call.
        st3 = td / "store3"
        png_agent = td / "agent.png"
        stream_body = "\n".join(json.dumps(r) for r in [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*", "ops": GRADE_A,
                        "actor": {"kind": "human", "id": "u"}, "message": "A"}},
            {"jsonrpc": "2.0", "id": 3, "method": "render",
             "params": {"doc": "d1", "branch": "main", "out_path": str(png_agent),
                        "output": {"bit_depth": 16, "format": "png"}}},
        ])
        sr = run([STUDIO, "agent", "--store", str(st3), "--rpc", stream_body], timeout=300)
        m_out = [json.loads(l) for l in (sr.stdout or "").splitlines() if l.strip()]
        check("P2_2g_agent_stream_replies", len(m_out) == 3,
              f"{len(m_out)} replies; {sr.stderr[-200:]}")
        inner = res(m_out[2]) if len(m_out) == 3 else {}
        check("P2_2h_agent_pixels_equal_rpc",
              inner.get("pixels_sha256") == rrpc.get("pixels_sha256"),
              f"{inner.get('pixels_sha256')} vs {rrpc.get('pixels_sha256')}")
        check("P2_2i_agent_render_key_equal", inner.get("render_key") == rrpc.get("render_key"))
        check("P2_2j_agent_file_sha_equal", sha256_file(png_agent) == sha256_file(png_rpc),
              f"{sha256_file(png_agent)[:16]} vs {sha256_file(png_rpc)[:16]}")
        check("P2_2k_agent_png_bytes_identical", png_pixels(png_agent) == png_pixels(png_rpc))

        # Cold blazingtable-cli: same edit-spec, same pixels.
        spec = td / "grade_a.json"
        spec.write_text(json.dumps({"ops": GRADE_A}))
        png_cli = td / "cli.png"
        rc = run([CLI, "render", dng, png_cli, "--edit-json", spec, "--overwrite", "--width", "640",
                  "--height", "480", "--log-json"])
        check("P2_2l_cli_render", rc.returncode == 0 and png_cli.exists(), rc.stderr[-200:])
        cli_px = png_pixels(png_cli)
        check("P2_2m_cli_geometry", cli_px[0] == w_rpc and cli_px[1] == h_rpc,
              f"{cli_px[0]}x{cli_px[1]} vs {w_rpc}x{h_rpc}")
        check("P2_2n_cli_pixels_equal_rpc", cli_px[3] == px_rpc,
              "cli vs studio pixel bytes differ")

        # Repeated render in one kernel session is stable.
        out5, _ = rpc_seq(st2, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "render",
             "params": {"doc": "d1", "branch": "main", "cache_only": True}},
            {"jsonrpc": "2.0", "id": 3, "method": "render",
             "params": {"doc": "d1", "branch": "main", "cache_only": True}},
        ])
        rep1, rep2 = res(out5[1]), res(out5[2])
        check("P2_2o_repeat_render_stable",
              rep1.get("pixels_sha256") == rep2.get("pixels_sha256") == rrpc.get("pixels_sha256"),
              f"{rep1.get('pixels_sha256')} / {rep2.get('pixels_sha256')}")
        check("P2_2p_repeat_render_one_decode", rep2.get("decode_count") == 1)

        # ---------------------------------------------------------------
        # 3. ViewOptions never alter grade / hashes / exports
        # ---------------------------------------------------------------
        st4 = td / "store4"
        plain = td / "view_off.png"
        viewed = td / "view_on.png"
        out6, err6 = rpc_seq(st4, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*", "ops": GRADE_A,
                        "actor": {"kind": "human", "id": "u"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "render",
             "params": {"doc": "d1", "branch": "main", "out_path": str(plain),
                        "output": {"bit_depth": 16}}},
            {"jsonrpc": "2.0", "id": 4, "method": "render",
             "params": {"doc": "d1", "branch": "main", "out_path": str(viewed),
                        "output": {"bit_depth": 16},
                        "view": {"edr": True, "zebras": True, "soft_proof": True,
                                 "soft_proof_profile": "display-p3", "zoom": 4.0}}},
            {"jsonrpc": "2.0", "id": 5, "method": "doc.get", "params": {"doc": "d1", "branch": "main"}},
        ])
        p0, p1 = res(out6[2]), res(out6[3])
        check("P2_3a_render_ok", bool(p0.get("pixels_sha256")) and bool(p1.get("pixels_sha256")),
              (err6[-200:] + str(p0)[:160]))
        check("P2_3b_view_render_key_unchanged", p0.get("render_key") == p1.get("render_key"),
              f"{p0.get('render_key')} vs {p1.get('render_key')}")
        check("P2_3c_view_pixels_unchanged", p0.get("pixels_sha256") == p1.get("pixels_sha256"))
        check("P2_3d_view_file_unchanged", sha256_file(plain) == sha256_file(viewed))
        check("P2_3e_view_does_not_touch_grade",
              res(out6[4]).get("graph", {}).get("graph_hash") == p0.get("graph_hash"))

        # The same grade rendered cold in a *fresh* kernel with view opts still
        # matches the plain export (no leak into storage).
        out7, _ = rpc_seq(td / "store5", [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*", "ops": GRADE_A,
                        "actor": {"kind": "human", "id": "u"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "render",
             "params": {"doc": "d1", "branch": "main", "cache_only": True,
                        "view": {"edr": True, "zebras": True}}},
        ])
        check("P2_3f_fresh_kernel_view_matches",
              res(out7[2]).get("pixels_sha256") == p0.get("pixels_sha256"),
              str(res(out7[2]).get("pixels_sha256")))

        # ---------------------------------------------------------------
        # 4. AI Edit Ledger + CAS + undo/redo + doc.diff + branches
        # ---------------------------------------------------------------
        st6 = td / "store6"
        step1, e6 = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*", "ops": GRADE_A,
                        "actor": {"kind": "agent", "id": "session-1", "model": "claude-opus-4"},
                        "message": "agent grade A", "prompt": "warm it up"}},
        ])
        c1 = res(step1[1])
        check("P2_4a_first_commit", len(c1.get("commit", "")) == 64, (e6[-200:] + str(c1)[:200]))
        check("P2_4b_actor_recorded",
              c1.get("actor", {}).get("model") == "claude-opus-4", str(c1.get("actor")))

        # Stale expect_head -> REVISION_CONFLICT, and nothing is written.
        stale, e6b = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "0" * 64, "ops": GRADE_B,
                        "actor": {"kind": "human", "id": "u"}}},
        ])
        check("P2_4c_revision_conflict", err_type(stale[1]) == "REVISION_CONFLICT",
              f"{err_type(stale[1])} {e6b[-160:]}")

        # Missing actor.model for an agent is rejected (provenance is mandatory).
        bad_actor, _ = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": c1["commit"], "ops": GRADE_B,
                        "actor": {"kind": "agent", "id": "x"}}},
        ])
        check("P2_4d_agent_model_required", err_type(bad_actor[1]) == "INVALID_PARAM",
              err_type(bad_actor[1]))

        # Unknown op / field are typed, not silent.
        bad_op, _ = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*", "ops": [{"op": "nonexistent_op"}],
                        "actor": {"kind": "human", "id": "u"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*", "bogus_field": 1, "ops": GRADE_A,
                        "actor": {"kind": "human", "id": "u"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "no.such.method", "params": {"doc": "d1"}},
        ])
        check("P2_4e_unknown_op_typed", err_type(bad_op[1]) in ("UNKNOWN_METHOD", "INVALID_PARAM"),
              err_type(bad_op[1]))
        check("P2_4f_unknown_field_typed", err_type(bad_op[2]) == "UNKNOWN_FIELD",
              err_type(bad_op[2]))
        check("P2_4g_unknown_method_typed", err_type(bad_op[3]) == "UNKNOWN_METHOD",
              err_type(bad_op[3]))

        # CAS with the correct head succeeds and chains.
        chain, e6c = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": c1["commit"], "ops": GRADE_B,
                        "actor": {"kind": "agent", "id": "session-1", "model": "claude-opus-4"},
                        "message": "agent grade B", "prompt": "cool it down"}},
            {"jsonrpc": "2.0", "id": 3, "method": "doc.get", "params": {"doc": "d1", "branch": "main"}},
        ])
        c2 = res(chain[1])
        check("P2_4h_cas_success", len(c2.get("commit", "")) == 64 and c2["commit"] != c1["commit"],
              e6c[-200:])
        check("P2_4i_parent_chained",
              res(chain[2]).get("parents") == [c1["commit"]], str(res(chain[2]).get("parents")))

        led, e6d = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "ledger.list", "params": {"doc": "d1"}},
            {"jsonrpc": "2.0", "id": 3, "method": "ledger.verify", "params": {"doc": "d1"}},
        ])
        entries = res(led[1]).get("entries", [])
        check("P2_4j_ledger_entries", len(entries) == 2, f"{len(entries)}; {e6d[-160:]}")
        check("P2_4k_ledger_hash_chained",
              len(entries) == 2 and entries[0].get("prev_entry_hash") == entries[1].get("entry_hash"),
              str(entries[0].get("prev_entry_hash"))[:16])
        check("P2_4l_ledger_prompt_kept",
              any((e.get("prompt") or "").startswith("warm") or
                  (e.get("prompt") or "").startswith("cool") for e in entries),
              str([e.get("prompt") for e in entries]))
        check("P2_4m_ledger_verify_ok", res(led[2]).get("verified") is True,
              str(res(led[2]))[:200])

        undo, e6e = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.undo", "params": {"doc": "d1"}},
            {"jsonrpc": "2.0", "id": 3, "method": "doc.get", "params": {"doc": "d1"}},
            {"jsonrpc": "2.0", "id": 4, "method": "grade.redo", "params": {"doc": "d1"}},
            {"jsonrpc": "2.0", "id": 5, "method": "doc.get", "params": {"doc": "d1"}},
        ])
        check("P2_4n_undo_to_parent", res(undo[2]).get("commit") == c1["commit"],
              f"{res(undo[2]).get('commit','')[:12]}; {e6e[-160:]}")
        check("P2_4o_redo_to_child", res(undo[4]).get("commit") == c2["commit"],
              res(undo[4]).get("commit", "")[:12])

        diff, _ = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "doc.diff",
             "params": {"doc": "d1", "from": c1["commit"], "to": c2["commit"]}},
        ])
        dd = res(diff[1])
        check("P2_4p_doc_diff_changed_ops", "temperature" in " ".join(dd.get("changed_ops", [])),
              str(dd)[:200])
        check("P2_4q_doc_diff_identical_flag", dd.get("identical") is False)

        br, e6f = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "branch.create",
             "params": {"doc": "d1", "name": "experiment", "from": c1["commit"]}},
            {"jsonrpc": "2.0", "id": 3, "method": "branch.list", "params": {"doc": "d1"}},
            {"jsonrpc": "2.0", "id": 4, "method": "branch.checkout",
             "params": {"doc": "d1", "name": "experiment"}},
            {"jsonrpc": "2.0", "id": 5, "method": "doc.get", "params": {"doc": "d1"}},
            {"jsonrpc": "2.0", "id": 6, "method": "branch.delete",
             "params": {"doc": "d1", "name": "experiment"}},
            {"jsonrpc": "2.0", "id": 7, "method": "branch.list", "params": {"doc": "d1"}},
            {"jsonrpc": "2.0", "id": 8, "method": "branch.checkout",
             "params": {"doc": "d1", "name": "nope"}},
        ])
        names = [b.get("name") for b in res(br[2]).get("branches", [])]
        check("P2_4r_branch_created", "experiment" in names, f"{names}; {e6f[-160:]}")
        check("P2_4s_branch_checkout_head", res(br[4]).get("commit") == c1["commit"],
              res(br[4]).get("commit", "")[:12])
        check("P2_4t_delete_checked_out_refused", err_type(br[5]) == "INVALID_PARAM",
              f"{err_type(br[5])} {str(br[5])[:160]}")
        check("P2_4u_missing_branch_typed", err_type(br[7]) == "BRANCH_NOT_FOUND",
              err_type(br[7]))

        # render.compare: identical refs match, different refs do not.
        cmp_, e6g = rpc_seq(st6, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "render.compare",
             "params": {"doc": "d1", "a": c1["commit"], "b": c1["commit"]}},
            {"jsonrpc": "2.0", "id": 3, "method": "render.compare",
             "params": {"doc": "d1", "a": c1["commit"], "b": c2["commit"]}},
        ])
        same, other = res(cmp_[1]), res(cmp_[2])
        check("P2_4v_render_compare_identical",
              same.get("identical") is True and same.get("same_render_key") is True,
              (e6g[-160:] + str(same)[:160]))
        check("P2_4w_render_compare_differs", other.get("identical") is False)
        check("P2_4x_compare_single_decode", same.get("decode_count") == 1)

        # ---------------------------------------------------------------
        # 5. .btgrade round-trip + GRADE_UNSUPPORTED_CONSTRUCT refusal
        # ---------------------------------------------------------------
        st7 = td / "store7"
        grade_out = td / "round.btgrade"
        xr, e7 = rpc_seq(st7, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*", "ops": GRADE_A,
                        "actor": {"kind": "human", "id": "u"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "grade.export",
             "params": {"doc": "d1", "branch": "main", "path": str(grade_out)}},
            {"jsonrpc": "2.0", "id": 4, "method": "grade.import",
             "params": {"doc": "d1", "path": str(grade_out), "branch": "reimported"}},
        ])
        exp = res(xr[2])
        check("P2_5a_grade_export", exp.get("lossless") is True and grade_out.exists()
              and len(exp.get("grade_sha256", "")) == 64,
              (e7[-200:] + str(exp)[:200]))
        imp = res(xr[3])
        check("P2_5b_grade_import", len(imp.get("commit", "")) == 64,
              (e7[-160:] + str(imp)[:200]))
        same_px, e7b = rpc_seq(st7, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "render",
             "params": {"doc": "d1", "branch": "main", "cache_only": True}},
            {"jsonrpc": "2.0", "id": 3, "method": "render",
             "params": {"doc": "d1", "branch": "reimported", "cache_only": True}},
        ])
        ar, br2 = res(same_px[1]), res(same_px[2])
        check("P2_5c_grade_roundtrip_pixels_identical",
              ar.get("pixels_sha256") == br2.get("pixels_sha256"),
              f"{ar.get('pixels_sha256')} vs {br2.get('pixels_sha256')} {e7b[-120:]}")
        # The importer materialises the implicit identity `flip` entry, so the
        # imported graph may carry one extra identity op. The guarantee that
        # matters is idempotency: re-exporting the imported commit must produce
        # the exact same .btgrade bytes (no drift, no accumulated coercion).
        grade_again = td / "round2.btgrade"
        again, e7c = rpc_seq(st7, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.export",
             "params": {"doc": "d1", "branch": "reimported", "path": str(grade_again)}},
        ])
        check("P2_5d_grade_reexport_idempotent",
              sha256_file(grade_again) == sha256_file(grade_out),
              f"{sha256_file(grade_again)[:16]} vs {sha256_file(grade_out)[:16]} {e7c[-120:]}")

        # A studio-only op cannot be represented losslessly -> typed refusal.
        st8 = td / "store8"
        lossy_grade = td / "lossy.btgrade"
        lossy_ok = td / "lossy_allowed.btgrade"
        ly, e8 = rpc_seq(st8, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "d1", "expect_head": "*",
                        "ops": [{"op": "studio_note", "text": "agent annotation"}],
                        "actor": {"kind": "human", "id": "u"}}},
            {"jsonrpc": "2.0", "id": 3, "method": "grade.validate",
             "params": {"doc": "d1", "branch": "main"}},
            {"jsonrpc": "2.0", "id": 4, "method": "grade.export",
             "params": {"doc": "d1", "branch": "main", "path": str(lossy_grade)}},
            {"jsonrpc": "2.0", "id": 5, "method": "grade.export",
             "params": {"doc": "d1", "branch": "main", "path": str(lossy_ok),
                        "allow_lossy": True}},
        ])
        val = res(ly[2])
        # A studio-only op is a valid grade but has no .btgrade representation.
        lv, _ = rpc_seq(st7, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "d1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.validate",
             "params": {"doc": "d1", "branch": "main"}},
        ])
        lvv = res(lv[1])
        check("P2_5e0_grade_validate_lowers",
              lvv.get("lowers_to_pipeline") is True and lvv.get("grade_lossless") is True,
              str(lvv)[:240])
        check("P2_5e_grade_validate_reports_studio_only",
              val.get("valid") is True and val.get("grade_lossless") is False and
              any("studio_note" in c for c in val.get("unrepresentable_constructs", [])),
              (e8[-200:] + str(val)[:240]))
        check("P2_5f_unsupported_construct_refusal",
              err_type(ly[3]) == "GRADE_UNSUPPORTED_CONSTRUCT",
              f"{err_type(ly[3])} {str(ly[3])[:200]}")
        check("P2_5g_lossy_refusal_wrote_nothing", not lossy_grade.exists())
        check("P2_5h_allow_lossy_succeeds", bool(res(ly[4]).get("grade_sha256")) and
              lossy_ok.exists(), str(ly[4])[:200])
        check("P2_5i_lossy_reported_in_warnings",
              bool(res(ly[4]).get("warnings")) or res(ly[4]).get("lossless") is False,
              str(res(ly[4]))[:240])

        # ---------------------------------------------------------------
        # 5b. C ABI: linkable from plain C++ and a thin pass-through
        # ---------------------------------------------------------------
        capi = run([B / "test_studio_capi", str(td / "store_capi"), str(dng)])
        body = (capi.stdout or "") + (capi.stderr or "")
        check("P2_5j_capi_probe_pass", capi.returncode == 0, body[-400:])
        check("P2_5k_capi_covers_abi",
              all(f"CAPI_{n}" in body for n in range(1, 11)),
              [l for l in body.splitlines() if l.startswith("FAIL")][:4])

        # ---------------------------------------------------------------
        # 5c. drawable: ViewOptions are display-only, hashes unaffected
        # ---------------------------------------------------------------
        draw = run([B / "test_studio_drawable", str(td / "store_draw"), str(dng)])
        dbody = (draw.stdout or "") + (draw.stderr or "")
        check("P2_5l_drawable_probe_pass", draw.returncode == 0, dbody[-400:])
        check("P2_5m_drawable_covers_view_opts",
              all(f"DRAW_{n}" in dbody for n in (7, 8, 11, 12)),
              [l for l in dbody.splitlines() if l.startswith("FAIL")][:4])

        # ---------------------------------------------------------------
        # 6. audit: 0 forbidden libraries on the single binary + app
        # ---------------------------------------------------------------
        audit = run(["make", "audit"], timeout=600)
        body = (audit.stdout or "") + (audit.stderr or "")
        check("P2_6a_make_audit_pass", audit.returncode == 0, body[-400:])
        check("P2_6b_audit_covers_binary_and_app",
              "PASS" in body and body.count("PASS") >= 2 and "forbidden" in body,
              [l for l in body.splitlines() if l.startswith(("PASS", "FAIL"))][:4])
        otool = run(["otool", "-L", str(STUDIO)])
        forb = ("gtk", "gdk", "cairo", "pango", "glib", "X11", "OpenGL", "OpenCL",
                "onnx", "lensfun", "gphoto", "flickcurl", "colord")
        hits = [l.strip() for l in otool.stdout.splitlines()
                if any(f.lower() in l.lower() for f in forb)]
        check("P2_6c_binary_zero_forbidden_libs", not hits, str(hits[:3]))

        # Version + exit codes (one binary, one usage screen per surface).
        ver = run([STUDIO, "--version"])
        check("P2_6d_version", ver.returncode == 0 and ver.stdout.startswith("blazingtable "),
              ver.stdout.strip())
        bad = run([STUDIO, "agent", "--store", str(td / "s9"), "--rpc", "{not json"])
        lineout = (bad.stdout or "").strip()
        ok_parse_err = (bad.returncode == 0 and '"error"' in lineout)
        check("P2_6e_malformed_request_typed", ok_parse_err, lineout[:240])
        noargs = run([STUDIO, "agent"])
        check("P2_6f_usage_exit_code", noargs.returncode == 2, str(noargs.returncode))

        # The descriptor is the method catalogue: same op count as the schema.
        dj, derr6 = describe()
        methods = {m.get("method") for m in dj.get("methods", [])}
        check("P2_6g_describe_methods", len(methods) >= 20, f"{len(methods)} methods {derr6[-120:]}")
        check("P2_6h_describe_matches_dispatch",
              dj.get("op_count") == len(json.loads(run([CLI, "schema", "ops"]).stdout)) and
              all(len(m.get("required", [])) == len(set(m.get("required", [])))
                  for m in dj.get("methods", [])),
              "descriptor op_count must equal `schema ops`")

        # ---------------------------------------------------------------
        # 7. Hardening regressions (F1-F7 + CLI UX)
        # ---------------------------------------------------------------
        st8 = td / "store8"
        # F1: hostile document IDs and branch names must never escape --store.
        escaped = td / "escaped_doc"
        hostile_docs = ["../escaped_doc", "/tmp/pwn", "a/b", "a\\b", "", "x" * 200]
        f1_ok = True
        for hdoc in hostile_docs:
            resp, _ = rpc(st8, "doc.open", {"doc": hdoc, "path": str(dng)})
            if err_type(resp) != "INVALID_PARAM":
                f1_ok = False
        check("P2_7a_f1_doc_id_sandbox", f1_ok and not escaped.exists(),
              f"escaped={escaped.exists()}")

        # Open a valid doc and seed an initial commit for subsequent F1..F6 checks.
        utf8_msg = "Warm sunset \u2014 \u5915\u713c\u3051 \U0001f305"
        open8, _ = rpc_seq(st8, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "h1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "branch.create",
             "params": {"doc": "h1", "name": "../pwn"}},
            {"jsonrpc": "2.0", "id": 3, "method": "branch.create",
             "params": {"doc": "h1", "name": "a/b"}},
            {"jsonrpc": "2.0", "id": 4, "method": "grade.apply",
             "params": {"doc": "h1", "branch": "main", "expect_head": "*", "ops": GRADE_A,
                        "actor": {"kind": "agent", "id": "a1", "model": "test-model"},
                        "message": utf8_msg}},
            {"jsonrpc": "2.0", "id": 5, "method": "grade.validate",
             "params": {"doc": "h1", "ops": GRADE_A}},
            {"jsonrpc": "2.0", "id": 6, "method": "grade.validate",
             "params": {"doc": "h1", "ops": [{"op": "studio_note", "text": "agent annotation"}]}},
            {"jsonrpc": "2.0", "id": 7, "method": "ledger.list", "params": {"doc": "h1"}},
            {"jsonrpc": "2.0", "id": 8, "method": "ledger.verify", "params": {"doc": "h1"}},
        ])
        check("P2_7b_f1_branch_name_sandbox",
              err_type(open8[1]) == "INVALID_PARAM" and err_type(open8[2]) == "INVALID_PARAM",
              f"{err_type(open8[1])}/{err_type(open8[2])}")

        # F2: grade.validate reports real valid/operable/errors fields.
        va, vs = res(open8[4]), res(open8[5])
        check("P2_7c_f2_grade_validate_fields",
              va.get("valid") is True and va.get("operable") is True and va.get("errors") == []
              and vs.get("valid") is True and vs.get("operable") is False
              and vs.get("grade_lossless") is False,
              f"va={va} vs={vs}")

        # F4: 3-byte UTF-8 + 4-byte emoji round-trip through the ledger.
        entries = res(open8[6]).get("entries", [])
        lv_clean = res(open8[7])
        check("P2_7d_f4_utf8_ledger_roundtrip",
              any(e.get("message") == utf8_msg for e in entries) and lv_clean.get("ok") is True,
              f"entries={len(entries)} ok={lv_clean.get('ok')} msgs={[e.get('message') for e in entries][:2]}")
        head_before_race = res(open8[3]).get("commit", "")

        # F5: cross-process flock() CAS lock under concurrent contention.
        from concurrent.futures import ThreadPoolExecutor
        def race_commit(idx):
            return rpc_seq(st8, [
                {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
                 "params": {"doc": "h1", "path": str(dng)}},
                {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
                 "params": {"doc": "h1", "branch": "main", "expect_head": head_before_race,
                            "ops": [{"op": "exposure", "params": {"exposure": 0.1 * (idx + 1)}}],
                            "actor": {"kind": "agent", "id": f"w{idx}", "model": "test-model"},
                            "message": f"race {idx}"}},
            ])[0][1]
        with ThreadPoolExecutor(max_workers=6) as pool:
            race_res = list(pool.map(race_commit, range(6)))
        race_wins = [r for r in race_res if "result" in r]
        race_conflicts = [r for r in race_res if err_type(r) == "REVISION_CONFLICT"]
        check("P2_7e_f5_cross_process_cas_flock",
              len(race_wins) == 1 and len(race_conflicts) == 5,
              f"wins={len(race_wins)} conflicts={len(race_conflicts)}")

        # F3 + F6: tampered ledger is reported cleanly by ledger.verify (result.ok=False,
        # no bogus top-level RPC error) AND grade.import propagates that failure.
        grade_tmp = td / "h1.btgrade"
        exp_out, _ = rpc_seq(st8, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "h1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "grade.export",
             "params": {"doc": "h1", "branch": "main", "path": str(grade_tmp)}},
        ])
        ledger_path = st8 / "docs" / "h1" / "ledger.ndjson"
        orig_ledger = ledger_path.read_text(encoding="utf-8")
        ledger_path.write_text(orig_ledger.replace("Warm sunset", "Tampered!!!"), encoding="utf-8")
        tamper_out, _ = rpc_seq(st8, [
            {"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "h1", "path": str(dng)}},
            {"jsonrpc": "2.0", "id": 2, "method": "ledger.verify", "params": {"doc": "h1"}},
            {"jsonrpc": "2.0", "id": 3, "method": "grade.import",
             "params": {"doc": "h1", "branch": "imp_fail", "path": str(grade_tmp),
                        "actor": {"kind": "agent", "id": "a1", "model": "test-model"},
                        "message": "import"}},
        ])
        lv_bad = tamper_out[1]
        check("P2_7f_f3_ledger_verify_tamper_envelope",
              "error" not in lv_bad and res(lv_bad).get("ok") is False and bool(res(lv_bad).get("error")),
              str(lv_bad)[:200])
        check("P2_7g_f6_grade_import_propagates_ledger_error",
              err_type(tamper_out[2]) == "STORE_FAILURE",
              str(tamper_out[2])[:200])

        # F7: SourceCache invalidates when the underlying file changes on disk.
        st8_cache = td / "store8_cache"
        mut_dng = td / "mutable.dng"
        shutil.copy2(dng, mut_dng)
        proc = subprocess.Popen(
            [str(STUDIO), "agent", "--store", str(st8_cache), "--rpc-file", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            def send_one(req):
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                return json.loads(proc.stdout.readline())
            r1 = send_one({"jsonrpc": "2.0", "id": 1, "method": "doc.open",
                           "params": {"doc": "m1", "path": str(mut_dng)}})
            s1 = send_one({"jsonrpc": "2.0", "id": 2, "method": "studio.status"})
            # Replace mutable.dng with xtrans.dng (different size/content/mtime).
            shutil.copy2(xt, mut_dng)
            now = os.stat(mut_dng).st_mtime + 2.0
            os.utime(mut_dng, (now, now))
            r2 = send_one({"jsonrpc": "2.0", "id": 3, "method": "doc.open",
                           "params": {"doc": "m2", "path": str(mut_dng)}})
            s2 = send_one({"jsonrpc": "2.0", "id": 4, "method": "studio.status"})
            proc.stdin.close()
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
        check("P2_7h_f7_source_cache_invalidation",
              res(s1).get("decode_count") == 1 and res(s2).get("decode_count") == 2
              and res(r1).get("source_hash") != res(r2).get("source_hash"),
              f"decodes={res(s1).get('decode_count')}->{res(s2).get('decode_count')}")

        # F8 / CLI UX: --help exits 0 and writes structured help to stdout.
        hlp = run([STUDIO, "agent", "--help"])
        check("P2_7i_f8_cli_help_stdout",
              hlp.returncode == 0 and "Exit codes:" in hlp.stdout and "Error codes" in hlp.stdout
              and hlp.stderr == "",
              f"rc={hlp.returncode} stderr_len={len(hlp.stderr)}")
    finally:
        shutil.rmtree(td, ignore_errors=True)

    print()
    if fail:
        print(f"FAILED {len(fail)} check(s):")
        for n, d in fail:
            print(" -", n, d[:200])
        return 1
    print("ALL STAGE 2 STUDIO KERNEL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
