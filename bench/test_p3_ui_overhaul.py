#!/usr/bin/env python3
"""P3 desktop smoke checks. Run after building the app and Studio core on macOS.

This exercises the actual app screenshot path and Studio C ABI on synthetic RAW.
Source checks are structural checks only; they do not prove GUI interactions.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
APP = BUILD / "Blazingtable.app/Contents/MacOS/Blazingtable"
GEN = BUILD / "gen_torture_dng"
SCRATCH = Path(os.environ.get("P3_EVIDENCE_DIR", Path(tempfile.gettempdir()) / "blazingtable-p3-evidence"))
FAILURES = []
SKIPS = []


def check(name, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'} {name} {detail}", flush=True)
    if not condition:
        FAILURES.append(name)


def skip(name, reason):
    print(f"SKIP {name} {reason}", flush=True)
    SKIPS.append(name)


def run(args, timeout=120):
    return subprocess.run([str(x) for x in args], cwd=ROOT, capture_output=True,
                          text=True, timeout=timeout)


PROBE = r'''#include "studio/studio_capi.h"
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <string>
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 4) return 2;
    auto *s = bt_studio_create(argv[3], argv[1]);
    if (!s) return 3;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)bt_studio_get_mtl_device(s);
    if (!dev) { bt_studio_destroy(s); return 4; }
    std::string req = std::string("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"doc.open\",\"params\":{\"doc\":\"p3\",\"path\":\"") + argv[2] + "\"}}";
    char *reply = bt_studio_rpc(s, req.c_str());
    bool opened = reply && std::strstr(reply, "\"result\"");
    if (!opened && reply) std::fprintf(stderr, "open: %s\n", reply);
    if (reply) bt_studio_free_string(reply);
    if (!opened) { bt_studio_destroy(s); return 5; }
    const char *grade = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"grade.apply\",\"params\":{\"doc\":\"p3\",\"expect_head\":\"*\",\"ops\":[{\"op\":\"exposure\",\"params\":{\"exposure\":0.5}}],\"actor\":{\"kind\":\"human\",\"id\":\"test\"}}}";
    reply = bt_studio_rpc(s, grade);
    bool applied = reply && std::strstr(reply, "\"commit\"");
    if (!applied && reply) std::fprintf(stderr, "grade: %s\n", reply);
    if (reply) bt_studio_free_string(reply);
    if (!applied) { bt_studio_destroy(s); return 7; }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:320 height:240 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:d];
    bt_studio_stats_c stats{}; char err[512] = {};
    bool rendered = tex && bt_studio_render_original_to_texture(s, "p3", (__bridge void *)tex, nullptr, &stats, err, sizeof(err));
    uint32_t hist[1024] = {};
    bool got_hist = rendered && bt_studio_get_scopes_histogram(s, hist);
    unsigned long long sum = 0; for (auto v : hist) sum += v;
    std::printf("device=%d original=%d histogram=%d samples=%llu nan=%u inf=%u error=%s\n", dev != nil, rendered, got_hist, sum, stats.nan_count, stats.inf_count, err);
    bt_studio_destroy(s);
    return rendered && got_hist && sum && !stats.nan_count && !stats.inf_count ? 0 : 6;
  }
}'''


def source_checks():
    app = ROOT / "src/app"
    files = list(app.rglob("*.swift"))
    all_source = "\n".join(p.read_text(encoding="utf-8") for p in files)
    main = (app / "main.swift").read_text(encoding="utf-8")
    tokens = (app / "Theme/DesignTokens.swift").read_text(encoding="utf-8")
    check("neutral_surround", "neutralGray" in tokens)
    check("speed_edit_keys", all(re.search(r'"' + key + r'"', main[main.find('speedEditKeys'):main.find('speedEditKeys') + 180]) for key in ('q', 'w', 'a', 's', '1', '2', 'z')))
    for name in ("BranchGraphView", "AIEditLedgerView"):
        check(name, bool(re.search(r'\b(?:struct|class)\s+' + name + r'\b', all_source)) and len(re.findall(r'\b' + name + r'\b', all_source)) > 1, "declared and used")
    check("burst_grouping", bool(re.search(r'\b(?:burstGroups?|groupBursts?|groupedBursts?)\b', all_source, re.I)))
    check("eye_compare_1_to_1", bool(re.search(r'(?:eye.{0,80}(?:compare|crop)|(?:compare|crop).{0,80}eye)', all_source, re.I | re.S)) and bool(re.search(r'(?:1:1|zoom100|zoomTo100)', all_source, re.I)))
    # Detect common raw JSON presentation patterns, not legitimate JSON parsing.
    exposed = []
    for p in files:
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r'(?:Text|TextEditor)\s*\([^\n]*(?:rawJSON|jsonString|jsonText)', line, re.I):
                exposed.append(f"{p.relative_to(ROOT)}:{n}")
    check("no_raw_json_presentation", not exposed, ", ".join(exposed[:8]))
    paths = []
    needles = ("/" + "Users/", "/" + "Volumes/")
    for base in (ROOT / "src", ROOT / "bench", ROOT / "design_system", ROOT / "CMakeLists.txt"):
        for p in ([base] if base.is_file() else base.rglob("*")):
            if not p.is_file(): continue
            try:
                for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    if any(s in line for s in needles): paths.append(f"{p.relative_to(ROOT)}:{n}")
            except (UnicodeError, OSError): pass
    check("no_personal_paths", not paths, ", ".join(paths[:8]))


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    check("app_binary", APP.is_file())
    if APP.is_file():
        r = run(["otool", "-L", APP])
        forbidden = ("gtk", "gdk", "cairo", "pango", "glib", "x11", "opengl", "opencl", "onnx", "lensfun", "gphoto", "flickcurl", "colord", "libraw", "metalfx")
        hits = [line.strip() for line in r.stdout.splitlines()[1:] if any(x in line.lower() for x in forbidden)]
        check("app_forbidden_libraries", r.returncode == 0 and not hits, str(hits) if hits else r.stderr.strip())
    else:
        skip("app_forbidden_libraries", "app binary missing")
    source_checks()
    if not GEN.is_file():
        # WHY: gen_torture_dng is an ALL-target build product (`make build`, and the
        # WHY: first step of `make check-fast`). Its absence means the Metal ABI probe
        # WHY: and the screenshot path were never exercised, which must not read as "OK".
        check("fixture_generator_built", False, f"missing {GEN} - run make build")
        check("metal_abi_probe", False, "synthetic RAW generator missing")
        check("app_screenshot", False, "synthetic RAW generator missing")
    else:
        check("fixture_generator_built", True)
        with tempfile.TemporaryDirectory(prefix="p3-test-", dir=SCRATCH) as tmp:
            td = Path(tmp)
            raw = td / "fixture.dng"
            generated = run([GEN, raw, "320", "240"])
            check("synthetic_raw", generated.returncode == 0 and raw.exists(), generated.stderr[-300:])
            if not raw.exists() or generated.returncode:
                skip("metal_abi_probe", "fixture generation failed")
                skip("app_screenshot", "fixture generation failed")
            else:
                probe = td / "probe.mm"
                probe.write_text(PROBE)
                turbojpeg_lib = Path("/opt/homebrew/opt/jpeg-turbo/lib")
                cmd = ["clang++", "-std=c++17", "-fobjc-arc", "-I", ROOT / "src", probe,
                       BUILD / "libblazingtable_core.a", BUILD / "third_party/libraw/libblazingtable_libraw.a"]
                if turbojpeg_lib.is_dir():
                    cmd += ["-L", turbojpeg_lib, f"-Wl,-rpath,{turbojpeg_lib}"]
                cmd += ["-lturbojpeg", "-lz", "-lcompression"]
                for framework in ("Foundation", "Metal", "MetalPerformanceShaders", "MetalKit", "CoreGraphics", "ImageIO", "CoreImage", "CoreVideo", "CoreML", "Vision", "Accelerate", "UniformTypeIdentifiers", "QuartzCore", "AppKit"):
                    cmd += ["-framework", framework]
                cmd += ["-o", td / "probe"]
                compiled = run(cmd)
                check("abi_probe_build", compiled.returncode == 0, compiled.stderr[-500:])
                if compiled.returncode == 0:
                    result = run([td / "probe", td / "store", raw, BUILD / "spatial_kernels.metallib"])
                    check("metal_abi_probe", result.returncode == 0, f"exit={result.returncode} " + (result.stdout + result.stderr)[-500:])
                else:
                    skip("metal_abi_probe", "probe did not compile")
                if APP.is_file():
                    shot = td / "app.png"
                    try:
                        result = run([APP, raw, "--screenshot", shot], timeout=45)
                        check("app_screenshot", result.returncode == 0 and shot.exists() and shot.stat().st_size > 1000, f"exit={result.returncode} " + result.stderr[-300:])
                    except subprocess.TimeoutExpired:
                        check("app_screenshot", False, "app did not exit within 45 seconds")
                else:
                    check("app_screenshot", False, f"app binary missing: {APP} - run make build")
    print(f"P3: {len(FAILURES)} failed, {len(SKIPS)} skipped")
    # WHY: a skipped contract check is an unverified claim, never a pass.
    return 1 if (FAILURES or SKIPS) else 0


if __name__ == "__main__":
    sys.exit(main())
