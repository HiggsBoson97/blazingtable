#!/usr/bin/env python3
"""P18 Integrated — unified end-to-end proof of the complete P18 stack.

The three P18 islands (retouch + dust radar, programmable Pro Color Engine, live GPU
pro scopes + ICC soft-proofing) are verified together, on the real built artifacts:

  1. halation parity      fused vs --no-fusion renders of the same specular produce a
                          non-zero red-orange glow (R > G > B) and match tightly.
  2. row-0 gamut count    out-of-gamut pixels on row 0 of the frame are counted by the
                          drawable soft-proof blit (a real Metal render_to_texture).
  3. combined render      retouch + curves + colorslice + skinuniformity + halation + agx
                          in one grade: 0 NaN / 0 Inf, exact .btgrade replay.
  4. combined studio      full P18 stack + ICC soft-proof + gamut warning + live GPU scopes
                          through the Studio Kernel: ViewOptions stay display-only (commit
                          hash and master export pixels unchanged), scopes.inspect and
                          dust.detect RPCs answer.
  5. 120 Hz combined      real read-only 24 MP Sony A7 II .ARW with the full stack active
                          scrubs at <= 8.33 ms p50 on 2560x1600 and 3840x2160 viewports.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
BT = BUILD / "blazingtable"
GEN = BUILD / "gen_torture_dng"
CORE = BUILD / "libblazingtable_core.a"
LIBRAW = BUILD / "third_party/libraw/libblazingtable_libraw.a"
METALLIB = BUILD / "spatial_kernels.metallib"

sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

FAILURES = []
SKIPS = []

FRAMEWORKS = ("Foundation", "Metal", "MetalPerformanceShaders", "MetalKit", "CoreGraphics",
              "ImageIO", "CoreImage", "CoreVideo", "CoreML", "Vision", "Accelerate",
              "UniformTypeIdentifiers", "QuartzCore", "AppKit")

# The combined P18 grade: every op of every track in one pipeline.
P18_OPS = [
    {"op": "retouch", "params": {"patchmatch_iters": 4, "spots": [
        {"kind": "heal", "x": 0.25, "y": 0.30, "src_x": 0.30, "src_y": 0.30,
         "radius": 0.030, "feather": 0.35, "opacity": 1.0, "space": "upright"},
        {"kind": "clone", "x": 0.62, "y": 0.52, "src_x": 0.68, "src_y": 0.52,
         "radius": 0.025, "feather": 0.35, "opacity": 1.0, "space": "upright"},
        {"kind": "remove", "x": 0.44, "y": 0.72, "src_x": 0.52, "src_y": 0.72,
         "radius": 0.022, "feather": 0.35, "opacity": 1.0, "space": "upright"},
    ]}},
    {"op": "curves", "params": {
        "luma": [0.0, 0.055, 0.15, 0.315, 0.5, 0.685, 0.85, 0.945, 1.0],
        "hue_vs_sat": [1.08, 1.08, 1.0, 1.0, 1.0, 1.0, 1.0, 1.05],
    }},
    {"op": "colorslice", "params": {
        "hue_center": 30.0, "hue_range": 60.0, "chroma_min": 0.02, "falloff": 0.35,
        "hue_shift": 2.0, "sat_shift": 0.10, "luma_shift": 0.02, "density": 0.25}},
    {"op": "skinuniformity", "params": {
        "hue_uniformity": 0.5, "chroma_uniformity": 0.4, "luma_uniformity": 0.25,
        "smoothness": 0.35}},
    {"op": "halation", "params": {
        "threshold": 0.85, "halation_strength": 0.45, "halation_radius": 18.0,
        "halation_hue": 12.0, "bloom_strength": 0.25, "bloom_radius": 28.0}},
    {"op": "agx", "params": {}},
]

HALATION_ONLY = [{"op": "halation", "params": {
    "threshold": 0.85, "halation_strength": 0.8, "halation_radius": 24.0,
    "halation_hue": 12.0, "bloom_strength": 0.8, "bloom_radius": 24.0}},
    {"op": "agx", "params": {}}]

ROW0_OPS = [{"op": "exposure", "params": {"exposure": 2.0}}]

# The real 24 MP Sony A7 II corpus stays read-only and is resolved at runtime: the
# worktree first, then the sibling checkout of the main tree.
CORPUS = next((p for p in (
    ROOT / "bench" / "corpus" / "sony-a7ii-random-100",
    ROOT.parent.parent / "blazingtable" / "bench" / "corpus" / "sony-a7ii-random-100",
) if p.is_dir()), ROOT / "bench" / "corpus" / "sony-a7ii-random-100")


def check(name, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'} {name} {detail}".rstrip(), flush=True)
    if not condition:
        FAILURES.append(name)
    return bool(condition)


def skip(name, reason):
    print(f"SKIP {name} {reason}", flush=True)
    SKIPS.append(name)


def run(args, timeout=300, stdin=None):
    return subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True,
                          text=True, timeout=timeout, input=stdin)


def compile_probe(src_text, out_path, td):
    src = td / (out_path.name + ".mm")
    src.write_text(src_text, encoding="utf-8")
    turbojpeg_lib = Path("/opt/homebrew/opt/jpeg-turbo/lib")
    cmd = ["clang++", "-std=c++20", "-O1", "-fobjc-arc", "-I", ROOT / "src", "-I", BUILD,
           src, CORE, LIBRAW]
    if turbojpeg_lib.is_dir():
        cmd += ["-L", turbojpeg_lib, f"-Wl,-rpath,{turbojpeg_lib}"]
    cmd += ["-lturbojpeg", "-lz", "-lcompression"]
    for fw in FRAMEWORKS:
        cmd += ["-framework", fw]
    cmd += ["-o", out_path]
    r = run(cmd, timeout=300)
    return r.returncode == 0, r.stderr[-1200:]


def srgb_oetf(x):
    return 12.92 * x if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055


def write_specular(path, width=320, height=220):
    """Bright neutral specular on dark ground (scene-linear up to ~6.0)."""
    rows = []
    cx, cy, sigma = 220.0, 70.0, 4.0
    for y in range(height):
        row = []
        for x in range(width):
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            v = 0.02 + 6.0 * math.exp(-d2 / (2.0 * sigma * sigma))
            s = int(round(srgb_oetf(min(v, 1.0)) * 65535))
            row.extend((s, s, s))
        rows.append(row)
    btio.write_png16_rgb(path, width, height, rows)
    return width, height


def write_row0_png(path, width=64, height=32):
    """Only the top row is a saturated red that leaves the sRGB gamut under +2 EV."""
    flat = bytearray()
    for y in range(height):
        for _x in range(width):
            flat += bytes((255, 0, 0) if y == 0 else (128, 128, 128))
    btio.write_png8_rgb(path, width, height, flat)
    return width, height


def probe_json(r, tag):
    lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
    try:
        return json.loads(lines[-1]), lines
    except Exception:
        return {"error": tag, "stdout": r.stdout[-800:], "stderr": r.stderr[-400:]}, lines

# ---------------------------------------------------------------------------
# Probe 0a — live scope blit orientation (ProScopeBlit + Core Image on Metal)
# ---------------------------------------------------------------------------
SCOPE_ORIENT_SWIFT = r'''import Foundation
import Metal
import CoreImage
import CoreGraphics

@main
struct Probe {
    static func main() {
        guard let dev = MTLCreateSystemDefaultDevice() else { fatalError("no Metal device") }
        guard let q = dev.makeCommandQueue() else { fatalError("no command queue") }
        let sd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 8,
                                                         height: 8, mipmapped: false)
        sd.usage = [.shaderRead]
        sd.storageMode = .shared
        guard let src = dev.makeTexture(descriptor: sd) else { fatalError("no source texture") }
        var srcBytes = [UInt8](repeating: 0, count: 8 * 8 * 4)
        for x in 0..<8 {
            // row 0 (top of the scope) = RED, row 7 (bottom) = BLUE, everything else black.
            srcBytes[(0 * 8 + x) * 4 + 0] = 255
            srcBytes[(7 * 8 + x) * 4 + 2] = 255
            for row in 0..<8 { srcBytes[(row * 8 + x) * 4 + 3] = 255 }
        }
        src.replace(region: MTLRegionMake2D(0, 0, 8, 8), mipmapLevel: 0,
                    withBytes: srcBytes, bytesPerRow: 8 * 4)

        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 16,
                                                         height: 8, mipmapped: false)
        dd.usage = [.renderTarget, .shaderRead, .shaderWrite]
        dd.storageMode = .shared
        guard let dst = dev.makeTexture(descriptor: dd) else { fatalError("no drawable texture") }

        let srgb = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let ctx = CIContext(mtlDevice: dev, options: [.cacheIntermediates: false])
        guard let raw = CIImage(mtlTexture: src, options: [.colorSpace: srgb]) else {
            fatalError("no CIImage")
        }
        let framed = ProScopeBlit.framed(raw, dstW: 16, dstH: 8)
        guard let cmd = q.makeCommandBuffer() else { fatalError("no command buffer") }
        ctx.render(framed, to: dst, commandBuffer: cmd,
                   bounds: CGRect(x: 0, y: 0, width: 16, height: 8), colorSpace: srgb)
        cmd.commit()
        cmd.waitUntilCompleted()

        var out = [UInt8](repeating: 0, count: 16 * 8 * 4)
        dst.getBytes(&out, bytesPerRow: 16 * 4, from: MTLRegionMake2D(0, 0, 16, 8), mipmapLevel: 0)
        func rgb(_ x: Int, _ y: Int) -> [Int] {
            let i = (y * 16 + x) * 4
            return [Int(out[i + 2]), Int(out[i + 1]), Int(out[i + 0])]
        }
        print("{\"top\":\(rgb(8, 0)),\"bottom\":\(rgb(8, 7)),\"mid\":\(rgb(8, 4)),"
            + "\"left\":\(rgb(0, 4)),\"right\":\(rgb(15, 4))}")
    }
}
'''


def scope_orientation_probe(td):
    """Deterministic proof that the live scope blit is upright on real Metal + Core Image."""
    src = td / "scope_orient.swift"
    exe = td / "scope_orient"
    src.write_text(SCOPE_ORIENT_SWIFT, encoding="utf-8")
    r = run(["swiftc", "-O", ROOT / "src/app/Theme/ProScopeBlit.swift", src, "-o", exe],
            timeout=180)
    check("scope_orient_swift_compiles", r.returncode == 0, (r.stderr or r.stdout)[-400:])
    if r.returncode != 0:
        return
    r = run([exe], timeout=120)
    d, _ = probe_json(r, "scope_orient")
    check("scope_orient_runs", not d.get("error"), str(d)[:200])
    if d.get("error"):
        return

    def near(got, want, tol=3):
        return len(got) == len(want) and all(abs(int(g) - int(w)) <= tol for g, w in zip(got, want))

    check("scope_orient_src_row0_lands_at_dst_top", near(d["top"], [255, 0, 0]), f"top={d['top']}")
    check("scope_orient_src_last_row_lands_at_dst_bottom", near(d["bottom"], [0, 0, 255]),
          f"bottom={d['bottom']}")
    check("scope_orient_middle_untouched", near(d["mid"], [0, 0, 0]), f"mid={d['mid']}")
    check("scope_orient_letterbox_matte_preserved",
          near(d["left"], [8, 9, 11]) and near(d["right"], [8, 9, 11]),
          f"left={d['left']} right={d['right']}")


# ---------------------------------------------------------------------------
# Probe 0b — strict retouch.spots[] schema on the Studio Kernel RPC boundary
# ---------------------------------------------------------------------------
ADVERSARIAL_SPOTS = [
    ("str_x", {"x": "oops"}),
    ("int_kind", {"kind": 123}),
    ("str_radius", {"radius": "big"}),
    ("bool_opacity", {"opacity": False}),
    ("null_src_x", {"src_x": None}),
    ("int_space", {"space": 1}),
    ("unknown_key", {"raduis": 0.1}),
]


def studio_strict_spots(td, fixture):
    """Every malformed/typoed spot must fail -32602 INVALID_PARAM without touching HEAD."""
    store = td / "strict_spots_store"
    reqs = [{"jsonrpc": "2.0", "id": 1, "method": "doc.open",
             "params": {"doc": "strict", "path": str(fixture)}},
            # Seed the chain so HEAD exists before the adversarial payloads.
            {"jsonrpc": "2.0", "id": 2, "method": "grade.apply",
             "params": {"doc": "strict", "expect_head": "*",
                        "ops": [{"op": "exposure", "params": {"exposure": 0.1}}],
                        "actor": {"kind": "human", "id": "p18-integrated"}}}]
    for i, (_tag, spot) in enumerate(ADVERSARIAL_SPOTS):
        reqs.append({"jsonrpc": "2.0", "id": 3 + i, "method": "grade.apply",
                     "params": {"doc": "strict", "expect_head": "*",
                                "ops": [{"op": "retouch", "params": {"spots": [spot]}}],
                                "actor": {"kind": "human", "id": "p18-integrated"}}})
    reqs.append({"jsonrpc": "2.0", "id": 99, "method": "doc.get", "params": {"doc": "strict"}})
    body = "\n".join(json.dumps(q) for q in reqs)
    r = run([BT, "agent", "--store", store, "--rpc-file", "-"], timeout=300, stdin=body)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    check("studio_spots_rpc_runs", r.returncode == 0 and len(lines) == len(reqs),
          f"rc={r.returncode} lines={len(lines)} {r.stderr[-300:]}")
    if r.returncode != 0 or len(lines) != len(reqs):
        return
    resp = [json.loads(ln) for ln in lines]
    opened = (resp[0].get("result") or {})
    check("studio_spots_doc_open", opened.get("doc") == "strict", str(resp[0])[:200])
    seeded = (resp[1].get("result") or {})
    head0 = seeded.get("commit", "")
    check("studio_spots_seed_commit", len(head0) == 64, str(resp[1])[:220])
    for i, (tag, _spot) in enumerate(ADVERSARIAL_SPOTS):
        e = resp[2 + i].get("error") or {}
        typ = (e.get("data") or {}).get("type")
        check(f"studio_spots_rejects_{tag}",
              e.get("code") == -32602 and typ == "INVALID_PARAM" and
              "INVALID_PARAM" in str(e.get("message", "")),
              json.dumps(resp[2 + i])[:220])
    head_after = ((resp[-1].get("result") or {}).get("commit") or "")
    check("studio_spots_ledger_head_unchanged", head_after == head0,
          f"{head0} -> {head_after}")


# ---------------------------------------------------------------------------
# Probe 0c — patches disable/remove honours every P18 op
# ---------------------------------------------------------------------------
PATCH_DISABLE_OPS = ("retouch", "curves", "colorslice", "skinuniformity", "halation")



def cli_validate_spots_probe(td):
    """CLI --validate must reject malformed/typoed retouch.spots[] fields."""
    bad = td / "bad_spots.json"
    bad.write_text(json.dumps({"ops": [{"op": "retouch", "params": {"spots": [
        {"x": "oops"},
        {"opacity": False},
        {"src_x": None},
        {"raduis": 0.1},
    ]}}]}))
    r = run([BT, "render", "--validate", bad], timeout=120)
    check("cli_validate_spots_rc3", r.returncode == 3,
          f"rc={r.returncode} {(r.stdout + r.stderr)[-300:]}")
    try:
        doc = json.loads(r.stdout)
    except Exception:
        doc = {}
    diags = doc.get("diagnostics") or []
    blob = json.dumps(diags) + r.stderr + r.stdout
    check("cli_validate_spots_diagnostics",
          doc.get("ok") is False and len(diags) >= 4 and "INVALID_PARAM_VALUE" in blob,
          blob[-300:])
    check("cli_validate_spots_unknown_key_named", "raduis" in blob, blob[-300:])

    good = td / "good_spots.json"
    good.write_text(json.dumps({"ops": [{"op": "retouch", "params": {"spots": [
        {"kind": "heal", "x": 0.5, "y": 0.5, "src_x": 0.5, "src_y": 0.5,
         "radius": 0.03, "feather": 0.35, "opacity": 1.0, "space": "upright"}]}}]}))
    rg = run([BT, "render", "--validate", good], timeout=120)
    check("cli_validate_spots_valid_accepted", rg.returncode == 0,
          (rg.stdout + rg.stderr)[-300:])


def patches_disable_probe(td, fixture):
    """`patches` disable must actually lower each P18 op to disabled/absent."""
    base_spec = td / "patch_baseline.json"
    base_spec.write_text(json.dumps({"ops": [{"op": op, "params": {}} for op in PATCH_DISABLE_OPS]}))
    base_grade = td / "patch_baseline.btgrade"
    r = run([BT, "render", fixture, td / "patch_baseline.png", "--edit-json", base_spec,
             "--overwrite", "--no-grade-autoload", "--write-grade", base_grade], timeout=240)
    check("patches_baseline_render_ok", r.returncode == 0, (r.stderr + r.stdout)[-400:])
    if r.returncode != 0:
        return
    rd = run([BT, "render", "--dump-grade-json", base_grade], timeout=120)
    check("patches_baseline_dump_ok", rd.returncode == 0, rd.stderr[-300:])
    if rd.returncode != 0:
        return
    base_ops = json.loads(rd.stdout).get("ops", [])
    for op in PATCH_DISABLE_OPS:
        rows = [o for o in base_ops if o.get("op") == op]
        check(f"patches_baseline_{op}_enabled",
              bool(rows) and all(o.get("enabled", True) for o in rows), repr(rows)[:200])

    spec = td / "patch_disable.json"
    spec.write_text(json.dumps({
        "ops": [{"op": op, "params": {}} for op in PATCH_DISABLE_OPS],
        "patches": [{"action": "disable", "op": op} for op in PATCH_DISABLE_OPS],
    }))
    png = td / "patch_disable.png"
    grade = td / "patch_disable.btgrade"
    r = run([BT, "render", fixture, png, "--edit-json", spec, "--overwrite",
             "--no-grade-autoload", "--write-grade", grade], timeout=240)
    check("patches_disable_render_ok", r.returncode == 0, (r.stderr + r.stdout)[-400:])
    if r.returncode != 0:
        return
    rd = run([BT, "render", "--dump-grade-json", grade], timeout=120)
    check("patches_disable_dump_ok", rd.returncode == 0, rd.stderr[-300:])
    if rd.returncode != 0:
        return
    dumped = json.loads(rd.stdout).get("ops", [])
    for op in PATCH_DISABLE_OPS:
        rows = [o for o in dumped if o.get("op") == op]
        # Disabled ops are omitted from the canonical dump; an enabled row would mean
        # the patch was silently ignored.
        check(f"patches_disable_{op}_disabled",
              all(not o.get("enabled", True) for o in rows), repr(rows)[:200])




# ---------------------------------------------------------------------------
# Probe 1 — row-0 out-of-gamut counting through the real drawable soft-proof blit
# ---------------------------------------------------------------------------
ROW0_PROBE = r'''#import "bridge/bt_capi.h"
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 6) return 2;
    const char* input = argv[1];
    const char* metallib = argv[2];
    const char* spec_path = argv[3];
    const int w = std::atoi(argv[4]);
    const int h = std::atoi(argv[5]);
    bt_engine_t* eng = bt_create(metallib);
    if (!eng) { std::printf("{\"error\":\"init\"}\n"); return 3; }
    char err[512] = {0};
    if (!bt_load_raw(eng, input, err, sizeof(err))) {
      std::printf("{\"error\":\"load\",\"detail\":\"%s\"}\n", err);
      bt_destroy(eng);
      return 4;
    }
    FILE* f = std::fopen(spec_path, "rb");
    if (!f) { std::printf("{\"error\":\"spec\"}\n"); bt_destroy(eng); return 5; }
    std::string js;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) js.append(buf, n);
    std::fclose(f);
    if (!bt_apply_json(eng, js.c_str(), "", err, sizeof(err))) {
      std::printf("{\"error\":\"apply\",\"detail\":\"%s\"}\n", err);
      bt_destroy(eng);
      return 6;
    }
    bt_set_display_options(eng, false, 2.5f, false, 0, false);
    id<MTLDevice> dev = (__bridge id<MTLDevice>)bt_get_mtl_device(eng);
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                                                     MTLPixelFormatRGBA8Unorm
                                                                                  width:w height:h
                                                                              mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:d];
    bt_stats_c st{};
    bt_set_soft_proof(eng, true, "srgb", true, 1);
    const bool rendered = bt_render_to_texture(eng, (__bridge void*)tex, &st);
    bt_scope_metrics_c m{};
    const bool have_m = bt_get_scope_metrics(eng, &m);
    bt_set_soft_proof(eng, false, "", false, 1);
    const bool rendered_off = bt_render_to_texture(eng, (__bridge void*)tex, &st);
    bt_scope_metrics_c m_off{};
    const bool have_off = bt_get_scope_metrics(eng, &m_off);
    std::printf(
        "{\"rendered\":%s,\"rendered_off\":%s,\"valid\":%s,\"oog_px\":%u,\"total_px\":%u,"
        "\"oog_pct\":%.4f,\"off_valid\":%s,\"off_oog_px\":%u,\"off_total_px\":%u,"
        "\"nan\":%u,\"inf\":%u,\"width\":%d,\"height\":%d}\n",
        rendered ? "true" : "false", rendered_off ? "true" : "false",
        have_m ? "true" : "false", m.gamut_out_of_gamut_pixels, m.gamut_total_pixels,
        m.gamut_out_of_gamut_pct, have_off ? "true" : "false",
        m_off.gamut_out_of_gamut_pixels, m_off.gamut_total_pixels,
        st.nan_count, st.inf_count, w, h);
    bt_destroy(eng);
    return rendered && have_m ? 0 : 7;
  }
}'''


# ---------------------------------------------------------------------------
# Probe 2 — Studio Kernel: combined P18 grade + display-only ViewOptions + RPCs
# ---------------------------------------------------------------------------
STUDIO_PROBE = r'''#include "studio/studio_capi.h"
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <string>

static std::string field(const std::string& body, const char* key) {
  const std::string pat = std::string("\"") + key + "\":";
  const size_t p = body.find(pat);
  if (p == std::string::npos) return std::string();
  size_t i = p + pat.size();
  if (i < body.size() && body[i] == '"') {
    const size_t start = ++i;
    while (i < body.size() && body[i] != '"') ++i;
    return body.substr(start, i - start);
  }
  const size_t start = i;
  while (i < body.size() && std::strchr("0123456789-.", body[i])) ++i;
  return body.substr(start, i - start);
}

static std::string rpc(bt_studio_t* s, const std::string& req) {
  char* r = bt_studio_rpc(s, req.c_str());
  std::string out = r ? r : "";
  if (r) bt_studio_free_string(r);
  return out;
}

static std::string read_file(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return std::string();
  std::string out;
  char buf[4096];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
  std::fclose(f);
  return out;
}

static std::string tex_hash(id<MTLTexture> t, id<MTLCommandQueue> q) {
  const NSUInteger w = t.width, h = t.height, bpr = w * 8;
  id<MTLBuffer> buf = [t.device newBufferWithLength:bpr * h options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [q commandBuffer];
  id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
  [b copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
          sourceSize:MTLSizeMake(w, h, 1) toBuffer:buf destinationOffset:0
   destinationBytesPerRow:bpr destinationBytesPerImage:bpr * h];
  [b endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  const unsigned char* p = (const unsigned char*)buf.contents;
  unsigned long long hsh = 1469598103934665603ull;
  for (size_t i = 0; i < size_t(bpr) * h; ++i) { hsh ^= p[i]; hsh *= 1099511628211ull; }
  char out[32];
  std::snprintf(out, sizeof(out), "%016llx", hsh);
  return std::string(out);
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 6) return 2;
    const char* store = argv[1];
    const char* input = argv[2];
    const char* ops_path = argv[3];
    const char* dust_dir = argv[4];
    const char* metallib = argv[5];
    bt_studio_t* s = bt_studio_create(metallib, store);
    if (!s) { std::printf("{\"error\":\"create\"}\n"); return 3; }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)bt_studio_get_mtl_device(s);
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const std::string open = rpc(s, std::string("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"doc.open\","
                                                "\"params\":{\"doc\":\"i1\",\"path\":\"") + input + "\"}}");
    const std::string ops = read_file(ops_path);
    const std::string apply = rpc(s, std::string("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"grade.apply\","
                                                 "\"params\":{\"doc\":\"i1\",\"expect_head\":\"*\",\"ops\":") +
                                   ops + ",\"actor\":{\"kind\":\"human\",\"id\":\"p18-integrated\"}}}");
    const std::string commit_before = field(apply, "commit");
    const std::string render_before = rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"render\",\"params\":"
                                             "{\"doc\":\"i1\",\"branch\":\"main\",\"cache_only\":true}}");
    const std::string pixels_before = field(render_before, "pixels_sha256");

    const NSUInteger tw = 640, th = 440;
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                                                      MTLPixelFormatRGBA16Float
                                                                                   width:tw height:th
                                                                              mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t_plain = [dev newTextureWithDescriptor:d];
    id<MTLTexture> t_view = [dev newTextureWithDescriptor:d];

    bt_studio_stats_c st_plain{}, st_view{};
    char e1[512] = {0}, e2[512] = {0};
    const bool ok_plain = bt_studio_render_to_texture(s, "i1", "main", (__bridge void*)t_plain,
                                                      nullptr, &st_plain, e1, sizeof(e1));
    bt_studio_scope_metrics_c sm_plain{};
    bt_studio_get_scope_metrics(s, &sm_plain);
    const std::string inspect_plain = rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"scopes.inspect\","
                                             "\"params\":{\"doc\":\"i1\"}}");

    bt_studio_view_opts_c view{};
    view.edr = true;
    view.zebras = false;
    view.soft_proof = true;
    view.soft_proof_color_space = 0;  // sRGB
    view.zoom = 1.0f;
    view.gamut_warning = true;
    view.soft_proof_icc_path = nullptr;
    const bool ok_view = bt_studio_render_to_texture(s, "i1", "main", (__bridge void*)t_view, &view,
                                                     &st_view, e2, sizeof(e2));
    bt_studio_scope_metrics_c sm{};
    const bool have_m = bt_studio_get_scope_metrics(s, &sm);
    id<MTLTexture> vs = (__bridge id<MTLTexture>)bt_studio_get_scope_texture(s, 0);
    id<MTLTexture> wf = (__bridge id<MTLTexture>)bt_studio_get_scope_texture(s, 1);
    id<MTLTexture> pd = (__bridge id<MTLTexture>)bt_studio_get_scope_texture(s, 2);
    const std::string inspect = rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"scopes.inspect\","
                                        "\"params\":{\"doc\":\"i1\"}}");

    const std::string dust = rpc(s, std::string("{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"dust.detect\","
                                                "\"params\":{\"paths\":[\"") + dust_dir +
                                   "\"],\"min_frames\":1,\"sensitivity\":0.5}}");

    const std::string render_after = rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"render\",\"params\":"
                                            "{\"doc\":\"i1\",\"branch\":\"main\",\"cache_only\":true}}");
    const std::string doc_after = rpc(s, "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"doc.get\",\"params\":"
                                           "{\"doc\":\"i1\"}}");
    const std::string head_after = field(doc_after, "commit");

    std::printf("%s\n", inspect.c_str());
    std::printf("%s\n", dust.c_str());
    std::printf(
        "{\"open\":%s,\"apply\":%s,\"render_plain\":%s,\"render_view\":%s,"
        "\"err_plain\":\"%s\",\"err_view\":\"%s\","
        "\"fp_plain\":\"%s\",\"fp_view\":\"%s\","
        "\"pixels_before\":\"%s\",\"pixels_after\":\"%s\","
        "\"commit_before\":\"%s\",\"head_after\":\"%s\","
        "\"metrics\":{\"valid\":%s,\"oog_px\":%u,\"total_px\":%u,\"oog_pct\":%.4f,"
        "\"luma_min\":%.5f,\"luma_p50\":%.5f,\"luma_max\":%.5f,"
        "\"skin\":%.4f,\"hue\":%.4f,\"chroma\":%.5f},"
        "\"plain_metrics\":{\"valid\":%s,\"oog_px\":%u,\"total_px\":%u},"
        "\"tex\":{\"vs\":%s,\"wf\":%s,\"pd\":%s,\"vs_w\":%lu,\"wf_h\":%lu,\"pd_w\":%lu},"
        "\"inspect_plain_valid\":%s,\"inspect_valid\":%s,\"inspect_oog_pct\":%s,"
        "\"nan\":%u,\"inf\":%u}\n",
        open.find("\"result\"") != std::string::npos ? "true" : "false",
        commit_before.empty() ? "false" : "true",
        ok_plain ? "true" : "false", ok_view ? "true" : "false", e1, e2,
        ok_plain ? tex_hash(t_plain, q).c_str() : "none",
        ok_view ? tex_hash(t_view, q).c_str() : "none",
        pixels_before.c_str(), field(render_after, "pixels_sha256").c_str(),
        commit_before.c_str(), head_after.c_str(),
        have_m ? "true" : "false", sm.gamut_out_of_gamut_pixels, sm.gamut_total_pixels,
        sm.gamut_out_of_gamut_pct, sm.luma_min, sm.luma_p50, sm.luma_max,
        sm.vectorscope_skin_line_pct, sm.vectorscope_mean_hue_deg, sm.vectorscope_mean_chroma,
        sm_plain.valid ? "true" : "false", sm_plain.gamut_out_of_gamut_pixels,
        sm_plain.gamut_total_pixels,
        vs ? "true" : "false", wf ? "true" : "false", pd ? "true" : "false",
        (unsigned long)vs.width, (unsigned long)wf.height, (unsigned long)pd.width,
        inspect_plain.find("\"valid\":true") != std::string::npos ? "true" : "false",
        inspect.find("\"valid\":true") != std::string::npos ? "true" : "false",
        field(inspect, "gamut_out_of_gamut_pct").c_str(),
        st_view.nan_count, st_view.inf_count);
    bt_studio_destroy(s);
    return 0;
  }
}'''


# ---------------------------------------------------------------------------
# Probe 3 — combined P18 stack 120 Hz scrub benchmark (render_to_drawable)
# ---------------------------------------------------------------------------
BENCH_PROBE = r'''#import "metal/metal_engine.h"
#import "core/types.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 7) return 2;
    const char* input = argv[1];
    const char* metallib = argv[2];
    const int frames = std::atoi(argv[3]);
    const uint32_t w = uint32_t(std::atoi(argv[4]));
    const uint32_t h = uint32_t(std::atoi(argv[5]));
    const bool fused = std::atoi(argv[6]) != 0;
    bt::MetalEngine engine;
    std::string err;
    if (!engine.init(metallib, err)) { std::printf("{\"error\":\"init\",\"detail\":\"%s\"}\n", err.c_str()); return 3; }
    if (!engine.load_raw(input, err)) { std::printf("{\"error\":\"load\",\"detail\":\"%s\"}\n", err.c_str()); return 4; }

    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:
                                                                     MTLPixelFormatRGBA16Float
                                                                                  width:w height:h
                                                                              mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [engine.device() newTextureWithDescriptor:d];
    if (!tex) { std::printf("{\"error\":\"texture\"}\n"); return 5; }

    // Full combined P18 stack: retouch (heal + clone + PatchMatch remove) + curves +
    // colorslice + skinuniformity + halation + agx, with ICC soft proof, gamut
    // warning and live GPU scopes active on the drawable.
    bt::PipeState st;
    st.enable_fusion = fused;
    st.agx.enabled = true;
    st.exposure.enabled = true;
    st.exposure.ev = 0.35f;
    st.retouch.enabled = true;
    st.retouch.patchmatch_iters = 4;
    {
      bt::RetouchSpot heal;
      heal.kind = "heal"; heal.x = 0.25f; heal.y = 0.30f; heal.src_x = 0.30f; heal.src_y = 0.30f;
      heal.radius = 0.030f; heal.feather = 0.35f; heal.opacity = 1.0f; heal.space = "upright";
      st.retouch.spots.push_back(heal);
      bt::RetouchSpot clone = heal;
      clone.kind = "clone"; clone.x = 0.62f; clone.y = 0.52f; clone.src_x = 0.68f; clone.src_y = 0.52f;
      clone.radius = 0.025f;
      st.retouch.spots.push_back(clone);
      bt::RetouchSpot remove = heal;
      remove.kind = "remove"; remove.x = 0.44f; remove.y = 0.72f; remove.src_x = 0.52f; remove.src_y = 0.72f;
      remove.radius = 0.022f;
      st.retouch.spots.push_back(remove);
    }
    st.curves.enabled = true;
    {
      const float luma[9] = {0.0f, 0.055f, 0.15f, 0.315f, 0.5f, 0.685f, 0.85f, 0.945f, 1.0f};
      for (int i = 0; i < 9; ++i) st.curves.luma[i] = luma[i];
      st.curves.hue_vs_sat[0] = 1.08f; st.curves.hue_vs_sat[1] = 1.08f; st.curves.hue_vs_sat[7] = 1.05f;
    }
    st.colorslice.enabled = true;
    st.colorslice.hue_center = 30.0f; st.colorslice.hue_range = 60.0f;
    st.colorslice.hue_shift = 2.0f; st.colorslice.sat_shift = 0.10f;
    st.colorslice.luma_shift = 0.02f; st.colorslice.density = 0.25f;
    st.skinuniformity.enabled = true;
    st.skinuniformity.hue_uniformity = 0.5f; st.skinuniformity.chroma_uniformity = 0.4f;
    st.skinuniformity.luma_uniformity = 0.25f;
    st.halation.enabled = true;
    st.halation.halation_strength = 0.45f; st.halation.halation_radius = 18.0f;
    st.halation.bloom_strength = 0.25f; st.halation.bloom_radius = 28.0f;
    st.colorout.color_space = bt::OutputColorSpace::DisplayP3;
    st.colorout.display_p3 = true;
    st.soft_proof.enabled = true;
    st.soft_proof.profile = "srgb";
    st.soft_proof.gamut_warning = true;
    st.soft_proof.intent = 1;

    bt::PipeStats stats{};
    for (int i = 0; i < 6; ++i) {
      if (!engine.render_to_drawable(st, tex, stats, err)) {
        std::printf("{\"error\":\"warmup\",\"detail\":\"%s\"}\n", err.c_str());
        return 6;
      }
    }
    std::vector<double> ms;
    ms.reserve(size_t(frames));
    uint32_t dispatches = 0, nan = 0, inf = 0, spatial_passes = 0;
    for (int i = 0; i < frames; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = engine.render_to_drawable(st, tex, stats, err);
      const auto t1 = std::chrono::steady_clock::now();
      if (!ok) { std::printf("{\"error\":\"frame\",\"detail\":\"%s\"}\n", err.c_str()); return 7; }
      ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      dispatches = stats.dispatch_count;
      nan = stats.nan_count;
      inf = stats.inf_count;
      spatial_passes = stats.spatial_passes;
    }
    std::sort(ms.begin(), ms.end());
    const double p50 = ms[ms.size() / 2];
    const double p95 = ms[size_t(double(ms.size() - 1) * 0.95)];
    double mean = 0.0;
    for (double v : ms) mean += v;
    mean /= double(ms.size());

    bt::ScopeMetrics m;
    const bool have_m = engine.scope_metrics(m);
    std::printf(
        "{\"p50_ms\":%.4f,\"p95_ms\":%.4f,\"mean_ms\":%.4f,\"frames\":%d,\"dispatches\":%u,"
        "\"spatial_passes\":%u,\"nan\":%u,\"inf\":%u,\"width\":%u,\"height\":%u,"
        "\"metrics\":%s,\"oog_px\":%u,\"total_px\":%u,"
        "\"vectorscope_tex\":%s,\"waveform_tex\":%s,\"parade_tex\":%s,"
        "\"soft_proof_oog_px\":%u,\"soft_proof_total_px\":%u}\n",
        p50, p95, mean, frames, dispatches, spatial_passes, nan, inf,
        stats.out_width, stats.out_height, have_m ? "true" : "false",
        m.gamut_out_of_gamut_pixels, m.gamut_total_pixels,
        engine.scope_texture(0) != nullptr ? "true" : "false",
        engine.scope_texture(1) != nullptr ? "true" : "false",
        engine.scope_texture(2) != nullptr ? "true" : "false",
        stats.soft_proof_out_of_gamut_pixels, stats.soft_proof_total_pixels);
    return 0;
  }
}'''


def main():
    scratch = Path(os.environ.get("P18_INTEGRATED_EVIDENCE_DIR",
                                   Path(tempfile.gettempdir()) / "blazingtable-p18-integrated"))
    scratch.mkdir(parents=True, exist_ok=True)
    for name, path in (("blazingtable", BT), ("gen_torture_dng", GEN),
                       ("libblazingtable_core.a", CORE), ("spatial_kernels.metallib", METALLIB)):
        check(f"artifact_{name}", path.exists())
    if not (BT.exists() and CORE.exists() and METALLIB.exists()):
        print("P18 integrated: build artifacts missing")
        return 1
    # Every P18 Metal island must be linked into the one spatial_kernels.metallib.
    syms = run(["strings", "-a", METALLIB], timeout=120).stdout
    for kernel in ("retouch_pm_search_f4", "retouch_heal_relax_f4", "halation_extract_q4_f4",
                   "compute_pro_scopes_f4", "softproof_colorout_blit_f4",
                   "fused_pointwise_blit"):
        check(f"metallib_has_{kernel}", kernel in syms)

    with tempfile.TemporaryDirectory(prefix="p18int-", dir=scratch) as tmp:
        td = Path(tmp)

        # ---- probes ----------------------------------------------------------
        row0_probe = td / "row0_probe"
        ok_row, err_row = compile_probe(ROW0_PROBE, row0_probe, td)
        check("compile_row0_probe", ok_row, err_row)
        studio_probe = td / "studio_probe"
        ok_studio, err_studio = compile_probe(STUDIO_PROBE, studio_probe, td)
        check("compile_studio_probe", ok_studio, err_studio)
        bench_probe = td / "bench_probe"
        ok_bench, err_bench = compile_probe(BENCH_PROBE, bench_probe, td)
        check("compile_bench_probe", ok_bench, err_bench)
        if not ok_row:
            return 1

        # ---- fixtures --------------------------------------------------------
        specular = td / "specular.png"
        write_specular(specular)
        row0_png = td / "row0.png"
        row0_w, row0_h = write_row0_png(row0_png)
        fixture_dng = td / "fixture.dng"
        g = run([GEN, str(fixture_dng), "640", "440"], timeout=180)
        check("synthetic_raw_ready", g.returncode == 0 and fixture_dng.exists(), g.stderr[-300:])

        # ---- 0. scope blit orientation, strict spots[], patches disable ------
        scope_orientation_probe(td)
        cli_validate_spots_probe(td)
        if fixture_dng.exists():
            studio_strict_spots(td, fixture_dng)
            patches_disable_probe(td, fixture_dng)

        # ---- 1. fused vs --no-fusion halation parity -------------------------
        hal_spec = td / "halation.json"
        hal_spec.write_text(json.dumps({"ops": HALATION_ONLY}))
        base_spec = td / "halation_base.json"
        base_spec.write_text(json.dumps({"ops": [{"op": "agx", "params": {}}]}))
        fused_png = td / "halation_fused.png"
        unfused_png = td / "halation_nofusion.png"
        base_png = td / "halation_base.png"
        rf = run([BT, "render", specular, fused_png, "--edit-json", hal_spec, "--overwrite",
                  "--no-grade-autoload", "--log-json"], timeout=240)
        ru = run([BT, "render", specular, unfused_png, "--edit-json", hal_spec, "--overwrite",
                  "--no-grade-autoload", "--no-fusion", "--log-json"], timeout=240)
        rb = run([BT, "render", specular, base_png, "--edit-json", base_spec, "--overwrite",
                  "--no-grade-autoload"], timeout=240)
        check("halation_fused_renders", rf.returncode == 0, rf.stderr[-300:])
        check("halation_nofusion_renders", ru.returncode == 0, ru.stderr[-300:])
        check("halation_base_renders", rb.returncode == 0, rb.stderr[-300:])
        if rf.returncode == 0 and ru.returncode == 0 and rb.returncode == 0:
            jf, ju = json.loads(rf.stdout), json.loads(ru.stdout)
            check("halation_no_fusion_really_unfused",
                  jf["fused_ops"] > 0 and ju["fused_ops"] == 0 and
                  ju["dispatches"] > jf["dispatches"],
                  f"fused_ops={jf['fused_ops']}->{ju['fused_ops']} "
                  f"dispatches={jf['dispatches']}->{ju['dispatches']}")
            fused = btio.png_pixels16(fused_png)
            unfused = btio.png_pixels16(unfused_png)
            base = btio.png_pixels16(base_png)

            def px16(img, x, y):
                i = (y * img[0] + x) * img[2]
                return img[3][i], img[3][i + 1], img[3][i + 2]

            glow_pts = [(210, 70), (230, 70), (220, 60), (220, 80), (214, 64)]
            fused_glow = 0
            unfused_glow = 0
            for (x, y) in glow_pts:
                f0, u0, b0 = px16(fused, x, y), px16(unfused, x, y), px16(base, x, y)
                df = [f0[c] - b0[c] for c in range(3)]
                du = [u0[c] - b0[c] for c in range(3)]
                if df[0] > 150 and df[0] > df[1] > df[2]:
                    fused_glow += 1
                if du[0] > 150 and du[0] > du[1] > du[2]:
                    unfused_glow += 1
                check(f"halation_unfused_red_orange_{x}_{y}",
                      du[0] > 100 and du[0] > du[1] > du[2],
                      f"unfused glow delta=({du[0]},{du[1]},{du[2]})")
            check("halation_fused_glow_nonzero", fused_glow > 0, f"{fused_glow}/{len(glow_pts)}")
            check("halation_unfused_glow_nonzero", unfused_glow > 0, f"{unfused_glow}/{len(glow_pts)}")
            max_diff = 0
            sum_diff = 0
            n_diff = len(fused[3])
            for i in range(n_diff):
                d = abs(fused[3][i] - unfused[3][i])
                if d > max_diff:
                    max_diff = d
                sum_diff += d
            mean_diff = sum_diff / max(n_diff, 1)
            check("halation_fused_unfused_max_diff_tight", max_diff <= 12,
                  f"max={max_diff} LSB mean={mean_diff:.3f} LSB")
            check("halation_fused_unfused_mean_diff_tight", mean_diff <= 0.5,
                  f"mean={mean_diff:.4f} LSB")

        # ---- 2. row-0 out-of-gamut pixels are counted ------------------------
        row0_spec = td / "row0.json"
        row0_spec.write_text(json.dumps({"ops": ROW0_OPS}))
        r = run([row0_probe, row0_png, METALLIB, row0_spec, row0_w, row0_h], timeout=240)
        d_row, _ = probe_json(r, "row0")
        check("row0_probe_ok", not d_row.get("error") and d_row.get("rendered"), str(d_row)[:200])
        if not d_row.get("error"):
            check("row0_total_pixels_full_frame",
                  d_row["total_px"] == row0_w * row0_h,
                  f"total={d_row['total_px']} expected={row0_w * row0_h} (row 0 must be counted)")
            check("row0_out_of_gamut_counted", d_row["oog_px"] == row0_w,
                  f"oog={d_row['oog_px']} expected={row0_w} (exactly the top row)")
            check("row0_no_nan_inf", d_row["nan"] == 0 and d_row["inf"] == 0)
            check("row0_softproof_matches_plain_scope_gamut",
                  d_row["off_valid"] and d_row["off_oog_px"] == d_row["oog_px"] == row0_w,
                  f"soft-proof oog={d_row['oog_px']} plain oog={d_row['off_oog_px']} "
                  f"expected={row0_w}")

        # ---- 3. combined render + .btgrade round trip + zero NaN/Inf ---------
        ops_spec = td / "combined.json"
        ops_spec.write_text(json.dumps({"ops": P18_OPS}))
        ops_array = td / "combined_ops_array.json"
        ops_array.write_text(json.dumps(P18_OPS))
        combined_png = td / "combined.png"
        grade = td / "combined.btgrade"
        rc, so, se, _ = btio.run([BT, str(fixture_dng), str(combined_png), "--edit-json",
                                  str(ops_spec), "--overwrite", "--no-grade-autoload",
                                  "--write-grade", str(grade), "--log-json"], timeout=300)
        check("combined_render_ok", rc == 0, se[-400:])
        if rc == 0:
            log = json.loads(so)
            check("combined_render_zero_nan", log["audit"]["nan_count"] == 0, str(log.get("audit")))
            check("combined_render_zero_inf", log["audit"]["inf_count"] == 0, str(log.get("audit")))
        replay_png = td / "combined_replay.png"
        rc, rso, se, _ = btio.run([BT, str(fixture_dng), str(grade), str(replay_png),
                                   "--overwrite", "--no-grade-autoload", "--log-json"], timeout=300)
        check("combined_btgrade_replay_ok", rc == 0, se[-400:])
        if rc == 0:
            rlog = json.loads(rso)
            check("combined_btgrade_replay_zero_nan",
                  rlog["audit"]["nan_count"] == 0 and rlog["audit"]["inf_count"] == 0,
                  str(rlog.get("audit")))
            check("combined_btgrade_round_trip_exact",
                  btio.png_signature(combined_png) == btio.png_signature(replay_png),
                  "replay drifted from the direct render")

        # ---- 4. combined Studio drawable: display-only ViewOptions + RPCs -----
        if ok_studio and fixture_dng.exists():
            r = run([studio_probe, td / "store", fixture_dng, ops_array, fixture_dng, METALLIB],
                    timeout=300)
            d_st, lines = probe_json(r, "studio")
            check("studio_probe_ok", not d_st.get("error"), str(d_st)[:300])
            if not d_st.get("error"):
                check("studio_combined_open_apply", d_st["open"] and d_st["apply"], str(d_st)[:200])
                check("studio_drawable_plain_ok", d_st["render_plain"], d_st["err_plain"])
                check("studio_drawable_view_ok", d_st["render_view"], d_st["err_view"])
                check("studio_view_reaches_drawable", d_st["fp_view"] != d_st["fp_plain"],
                      f"{d_st['fp_plain']} vs {d_st['fp_view']}")
                check("studio_commit_hash_unchanged",
                      bool(d_st["commit_before"]) and d_st["commit_before"] == d_st["head_after"],
                      f"{d_st['commit_before']} vs {d_st['head_after']}")
                check("studio_master_export_pixels_unchanged",
                      bool(d_st["pixels_before"]) and d_st["pixels_before"] == d_st["pixels_after"],
                      f"{d_st['pixels_before']} vs {d_st['pixels_after']}")
                check("studio_view_zero_nan_inf", d_st["nan"] == 0 and d_st["inf"] == 0,
                      f"nan={d_st['nan']} inf={d_st['inf']}")
                mt = d_st["metrics"]
                check("studio_softproof_gamut_counted", mt["valid"] and mt["oog_px"] > 0,
                      f"oog={mt['oog_px']}/{mt['total_px']} ({mt['oog_pct']:.2f}%)")
                check("studio_scopes_textures_present",
                      d_st["tex"]["vs"] and d_st["tex"]["wf"] and d_st["tex"]["pd"] and
                      (d_st["tex"]["vs_w"], d_st["tex"]["wf_h"], d_st["tex"]["pd_w"]) == (256, 128, 384),
                      str(d_st["tex"]))
                check("studio_luma_metrics_sane",
                      mt["luma_min"] <= mt["luma_p50"] <= mt["luma_max"],
                      f"{mt['luma_min']:.4f} {mt['luma_p50']:.4f} {mt['luma_max']:.4f}")
                check("studio_scopes_inspect_rpc_valid", d_st["inspect_valid"],
                      lines[0][:200] if lines else "")
                check("studio_scopes_inspect_matches_metrics",
                      bool(d_st["inspect_oog_pct"]) and
                      abs(float(d_st["inspect_oog_pct"]) - mt["oog_pct"]) <= 0.05,
                      f"rpc={d_st['inspect_oog_pct']} direct={mt['oog_pct']:.4f}")
                dust_line = lines[1] if len(lines) > 1 else ""
                check("studio_dust_detect_rpc_ok", dust_line.find('"ok":true') >= 0, dust_line[:200])
                check("studio_dust_detect_rpc_reports_frames",
                      dust_line.find('"frames_used"') >= 0, dust_line[:200])

        # ---- 5. combined 120 Hz scrub on real 24 MP ARW ----------------------
        frames = sorted(CORPUS.glob("*.ARW")) if CORPUS.is_dir() else []
        if ok_bench and frames:
            arw = frames[0]
            for tag, vw, vh in (("retina_2560", 2560, 1600), ("uhd_4k", 3840, 2160)):
                r = run([bench_probe, arw, METALLIB, "12", vw, vh, "1"], timeout=600)
                d_b, _ = probe_json(r, f"bench_{tag}")
                check(f"bench_{tag}_runs", not d_b.get("error"), str(d_b)[:300])
                if d_b.get("error"):
                    continue
                check(f"bench_{tag}_120hz", d_b["p50_ms"] <= 8.33,
                      f"p50={d_b['p50_ms']:.2f} ms p95={d_b['p95_ms']:.2f} ms "
                      f"mean={d_b['mean_ms']:.2f} ms dispatches={d_b['dispatches']} "
                      f"spatial_passes={d_b['spatial_passes']}")
                check(f"bench_{tag}_zero_nan_inf", d_b["nan"] == 0 and d_b["inf"] == 0,
                      f"nan={d_b['nan']} inf={d_b['inf']}")
                check(f"bench_{tag}_stack_active",
                      d_b["metrics"] and d_b["vectorscope_tex"] and d_b["waveform_tex"] and
                      d_b["parade_tex"] and d_b["soft_proof_total_px"] > 0,
                      f"oog={d_b['soft_proof_oog_px']}/{d_b['soft_proof_total_px']}")

            # Combined master export of the same real frame, with ICC soft proof + warning.
            arw_png = td / "arw_softproof.png"
            r = run([BT, "render", arw, arw_png, "--edit-json", ops_spec, "--overwrite",
                     "--no-grade-autoload", "--soft-proof", "srgb", "--gamut-warning",
                     "--log-json"], timeout=900)
            check("arw_combined_softproof_render_ok", r.returncode == 0, r.stderr[-400:])
            if r.returncode == 0:
                j = json.loads(r.stdout)
                check("arw_combined_render_zero_nan_inf",
                      j["audit"]["nan_count"] == 0 and j["audit"]["inf_count"] == 0,
                      str(j.get("audit")))
                sp = j.get("soft_proof") or {}
                check("arw_combined_softproof_reported",
                      sp.get("enabled") is True and sp.get("profile") == "srgb" and
                      sp.get("out_of_gamut_pixels", 0) > 0, str(sp))
            arw_master = td / "arw_master.png"
            r2 = run([BT, "render", arw, arw_master, "--edit-json", ops_spec, "--overwrite",
                      "--no-grade-autoload", "--log-json"], timeout=900)
            check("arw_combined_master_render_ok", r2.returncode == 0, r2.stderr[-400:])
            if r2.returncode == 0:
                j2 = json.loads(r2.stdout)
                check("arw_combined_master_zero_nan_inf",
                      j2["audit"]["nan_count"] == 0 and j2["audit"]["inf_count"] == 0,
                      str(j2.get("audit")))
        else:
            skip("bench_combined_120hz", "24 MP Sony A7 II ARW corpus not present locally")

    print(f"P18 integrated: {len(FAILURES)} failed, {len(SKIPS)} skipped")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
