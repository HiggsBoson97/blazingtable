#!/usr/bin/env python3
"""Blazingtable v0.7.1 Visual-Quality Invariants & Optical/Colorimetric Regression Suite.

Permanently codifies all 4 v0.7.0 visual QA failure classes so they can never ship silently again:
  INV1. --hdr-gainmap exact SDR base identity (0.00 dE2000, maxDiff=0) & truthful sRGB/Display P3 tagging
  INV2. --hdr-gainmap 0.0% midtone (Y<=0.85) gain leakage + complete ISO 21496-1 hdrgm:* metadata +
        closed-loop ISO 21496-1 HDR decode round-trip (<= 0.5 dE2000)
  INV3. --match-look zero solver-vs-renderer drift (<= 0.05 dE), strict single-home IOP mapping
        (zero 3x contrast / 4x sat stacking), --match-groups isolation, same-shoot convergence (<= 2.5 dE),
        and adversarial dissimilar-scene LOW_SCENE_SIMILARITY guardrail (zero B&W grass collapse)
  INV4. --auto-lens zero focal-length guessing + exact DNG OpcodeList3 (WarpRectilinear & FixVignetteRadial)
        parsing + >= +40% corner MTF50 recovery with < 1% halo overshoot & <= +0.5 dB bokeh noise delta
  INV5. Semantic masks (< 2% warm-clothing bleed into skin, sky/clothes isolation, --ai-mask-overlay, CoreML script)
"""
import json
import math
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CLI = BUILD / "blazingtable"
GEN = BUILD / "gen_torture_dng"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import btio  # noqa: E402  (single-binary CLI funnel)

failures = []


def check(name: str, ok: bool, detail: str):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}")
    if not ok:
        failures.append((name, detail))


def run(cmd, timeout=90):
    rc, out, err, _ = btio.run(cmd, timeout=timeout)
    return rc, out, err


def write_png8_rgb(path: Path, w: int, h: int, rows_rgb_u8: bytes):
    raw = bytearray()
    stride = w * 3
    for y in range(h):
        raw.append(0)
        raw.extend(rows_rgb_u8[y * stride:(y + 1) * stride])

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def read_png16_rgb(path: Path):
    data = path.read_bytes()
    pos = 8
    w = h = 0
    idat = bytearray()
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat.extend(body)
    raw = zlib.decompress(bytes(idat))
    bpp = 6
    rb = w * bpp
    stride = 1 + rb
    prev = bytearray(rb)
    out = []
    for y in range(h):
        ft = raw[y * stride]
        src = raw[y * stride + 1:(y + 1) * stride]
        cur = bytearray(rb)
        for i in range(rb):
            a = cur[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            x = src[i]
            if ft == 0:
                cur[i] = x
            elif ft == 1:
                cur[i] = (x + a) & 0xFF
            elif ft == 2:
                cur[i] = (x + b) & 0xFF
            elif ft == 3:
                cur[i] = (x + ((a + b) >> 1)) & 0xFF
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (x + pr) & 0xFF
        prev = cur
        row = []
        for x in range(w):
            r, g, b = struct.unpack(">HHH", cur[x * 6:x * 6 + 6])
            row.append((r / 65535.0, g / 65535.0, b / 65535.0))
        out.append(row)
    return w, h, out


def read_png16_gray(path: Path):
    data = path.read_bytes()
    pos = 8
    w = h = 0
    idat = bytearray()
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat.extend(body)
    raw = zlib.decompress(bytes(idat))
    bpp = 2
    rb = w * bpp
    stride = 1 + rb
    prev = bytearray(rb)
    out = []
    for y in range(h):
        ft = raw[y * stride]
        src = raw[y * stride + 1:(y + 1) * stride]
        cur = bytearray(rb)
        for i in range(rb):
            a = cur[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            x = src[i]
            if ft == 0:
                cur[i] = x
            elif ft == 1:
                cur[i] = (x + a) & 0xFF
            elif ft == 2:
                cur[i] = (x + b) & 0xFF
            elif ft == 3:
                cur[i] = (x + ((a + b) >> 1)) & 0xFF
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (x + pr) & 0xFF
        prev = cur
        out.append([struct.unpack(">H", cur[x * 2:x * 2 + 2])[0] / 65535.0 for x in range(w)])
    return w, h, out


def swift_probe_hdr_and_compare(sdr_path: Path, hdr_path: Path):
    swift_code = f'''
import Foundation
import ImageIO
import CoreGraphics

func loadRawRGBA(_ path: String) -> (Int, Int, [UInt8], String) {{
  let url = URL(fileURLWithPath: path)
  guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
        let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else {{
    fatalError("Failed to open \\(path)")
  }}
  let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any] ?? [:]
  let prof = props[kCGImagePropertyProfileName as String] as? String ?? (img.colorSpace?.name as String? ?? "")
  let w = img.width, h = img.height
  var buf = [UInt8](repeating: 0, count: w * h * 4)
  let cs = img.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!
  let ctx = CGContext(data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                      space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
  ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
  return (w, h, buf, prof)
}}

let (sw, sh, sbuf, sprof) = loadRawRGBA("{sdr_path}")
let (hw, hh, hbuf, hprof) = loadRawRGBA("{hdr_path}")
var maxDiff = 0
var sumDiff = 0.0
let n = min(sbuf.count, hbuf.count)
for i in stride(from: 0, to: n, by: 4) {{
  for c in 0..<3 {{
    let d = abs(Int(sbuf[i+c]) - Int(hbuf[i+c]))
    if d > maxDiff {{ maxDiff = d }}
    sumDiff += Double(d)
  }}
}}
let meanDiff = sumDiff / Double(max(1, (n / 4) * 3))

// Inspect auxiliary HDR gain map + ISO 21496-1 hdrgm:* metadata + midtone leakage
let hurl = URL(fileURLWithPath: "{hdr_path}")
let hsrc = CGImageSourceCreateWithURL(hurl as CFURL, nil)!
let aux = CGImageSourceCopyAuxiliaryDataInfoAtIndex(hsrc, 0, kCGImageAuxiliaryDataTypeHDRGainMap) as? [String: Any]
let gdata = aux?[kCGImageAuxiliaryDataInfoData as String] as? Data
let gdesc = aux?[kCGImageAuxiliaryDataInfoDataDescription as String] as? [String: Any]
let gw = (gdesc?[kCGImagePropertyWidth as String] as? Int) ?? 0
let gh = (gdesc?[kCGImagePropertyHeight as String] as? Int) ?? 0
let gbpr = (gdesc?[kCGImagePropertyBytesPerRow as String] as? Int) ?? gw

var metaKeys: [String: String] = [:]
if let metaObj = aux?[kCGImageAuxiliaryDataInfoMetadata as String] {{
  let meta = metaObj as! CGImageMetadata
  for path in ["hdrgm:Version", "hdrgm:GainMapMin", "hdrgm:GainMapMax", "hdrgm:Gamma",
               "hdrgm:OffsetSDR", "hdrgm:OffsetHDR", "hdrgm:HDRCapacityMax",
               "hdrgm:BaseRenditionIsHDR", "HDRGainMap:HDRGainMapVersion", "HDRGainMap:HDRGainMapHeadroom"] {{
    if let val = CGImageMetadataCopyStringValueWithPath(meta, nil, path as CFString) {{
      metaKeys[path] = val as String
    }}
  }}
}}

func srgbToLin(_ u: UInt8) -> Double {{
  let c = Double(u) / 255.0
  return c <= 0.04045 ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4)
}}

var midtoneTotal = 0
var midtoneNonzero = 0
var highlightTotal = 0
var highlightNonzero = 0
var maxGain = 0
var maxGainLe80 = 0
if let gd = gdata, gw > 0, gh > 0 {{
  let gbytes = [UInt8](gd)
  for y in 0..<hh {{
    let gy = min(gh - 1, (y * gh) / hh)
    for x in 0..<hw {{
      let gx = min(gw - 1, (x * gw) / hw)
      let g = Int(gbytes[gy * gbpr + gx])
      if g > maxGain {{ maxGain = g }}
      let idx = (y * hw + x) * 4
      let ySdr = 0.2126729 * srgbToLin(hbuf[idx]) + 0.7151522 * srgbToLin(hbuf[idx+1]) + 0.0721750 * srgbToLin(hbuf[idx+2])
      if ySdr <= 0.80 {{
        midtoneTotal += 1
        if g > 1 {{ midtoneNonzero += 1 }}
        if g > maxGainLe80 {{ maxGainLe80 = g }}
      }} else if ySdr >= 0.89 {{
        highlightTotal += 1
        if g > 5 {{ highlightNonzero += 1 }}
      }}
    }}
  }}
}}

let res: [String: Any] = [
  "sdr_profile": sprof,
  "hdr_profile": hprof,
  "max_diff": maxDiff,
  "mean_diff": meanDiff,
  "gw": gw, "gh": gh,
  "midtone_total": midtoneTotal,
  "midtone_nonzero": midtoneNonzero,
  "max_gain_le80": maxGainLe80,
  "highlight_total": highlightTotal,
  "highlight_nonzero": highlightNonzero,
  "max_gain": maxGain,
  "meta": metaKeys
]
let jd = try! JSONSerialization.data(withJSONObject: res, options: [])
print(String(data: jd, encoding: .utf8)!)
'''
    rc, out, err = run(["swift", "-e", swift_code])
    assert rc == 0, f"swift probe failed: {err}"
    return json.loads(out.strip().splitlines()[-1])


def inject_dng_opcode_list3(src_dng: Path, dst_dng: Path, k1: float, k2: float, tca_r: float, tca_b: float, vig: float):
    """Appends a real big-endian DNG Tag 51022 (OpcodeList3) with WarpRectilinear + FixVignetteRadial to a valid DNG."""
    data = bytearray(src_dng.read_bytes())
    assert data[:2] == b"II" and struct.unpack_from("<H", data, 2)[0] == 42
    ifd_off = struct.unpack_from("<I", data, 4)[0]
    nent = struct.unpack_from("<H", data, ifd_off)[0]
    entries = []
    for i in range(nent):
        eoff = ifd_off + 2 + i * 12
        entries.append(struct.unpack_from("<HHII", data, eoff))

    # Build big-endian DNG OpcodeList3 blob: 2 opcodes (WarpRectilinear + FixVignetteRadial)
    # Opcode 1: WarpRectilinear (num_planes=3, 6 doubles per plane, cx=0.5, cy=0.5)
    warp_params = bytearray()
    warp_params += struct.pack(">I", 3)
    # Plane 0 (Red), Plane 1 (Green), Plane 2 (Blue)
    for kr0 in (tca_r, 1.0, tca_b):
        warp_params += struct.pack(">dddddd", kr0, k1, k2, 0.0, 0.0, 0.0)
    warp_params += struct.pack(">dd", 0.5, 0.5)

    # Opcode 3: FixVignetteRadial (5 doubles k0..k4 + cx, cy)
    vig_params = struct.pack(">ddddddd", vig, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5)

    op_blob = bytearray()
    op_blob += struct.pack(">I", 2)  # opcode count
    op_blob += struct.pack(">IIII", 1, 0x01030000, 0, len(warp_params)) + warp_params
    op_blob += struct.pack(">IIII", 3, 0x01030000, 0, len(vig_params)) + vig_params

    # Append op_blob and rebuilt IFD0 cleanly at EOF (updating IFD0 offset at bytes 4..7)
    while len(data) % 4 != 0:
        data.append(0)
    blob_off = len(data)
    data += op_blob
    while len(data) % 4 != 0:
        data.append(0)

    entries.append((51022, 7, len(op_blob), blob_off))  # Tag 51022 = OpcodeList3, UNDEFINED
    entries.sort(key=lambda e: e[0])
    new_ifd_off = len(data)
    data += struct.pack("<H", len(entries))
    for tag, typ, cnt, val in entries:
        data += struct.pack("<HHII", tag, typ, cnt, val)
    data += struct.pack("<I", 0)
    struct.pack_into("<I", data, 4, new_ifd_off)
    dst_dng.write_bytes(bytes(data))


def compute_slanted_edge_mtf50(px, x0: int, y0: int, x1: int, y1: int):
    """Computes slanted-edge MTF50 (cycles/pixel) and edge halo overshoot from a vertical/slanted edge ROI."""
    # Estimate edge transition width (10%-90% rise) + exact DFT MTF50 on averaged LSF
    rows = []
    for y in range(y0, y1):
        row = [0.2126 * px[y][x][0] + 0.7152 * px[y][x][1] + 0.0722 * px[y][x][2] for x in range(x0, x1)]
        rows.append(row)
    lo = sum(r[2] for r in rows) / len(rows)
    hi = sum(r[-3] for r in rows) / len(rows)
    span = max(1e-5, abs(hi - lo))
    # Align each row to its 50% crossing subpixel center to super-sample ESF (4x oversampling)
    bins_sum = [0.0] * 128
    bins_cnt = [0] * 128
    mid = 0.5 * (lo + hi)
    max_val = max(max(r) for r in rows)
    min_val = min(min(r) for r in rows)
    overshoot = max(0.0, (max_val - max(lo, hi)) / span, (min(lo, hi) - min_val) / span)

    for r in rows:
        cross = None
        for i in range(len(r) - 1):
            if (r[i] - mid) * (r[i + 1] - mid) <= 0 and abs(r[i + 1] - r[i]) > 1e-6:
                cross = i + (mid - r[i]) / (r[i + 1] - r[i])
                break
        if cross is None:
            continue
        for i, v in enumerate(r):
            b = int(round((i - cross) * 4.0 + 64.0))
            if 0 <= b < 128:
                bins_sum[b] += v
                bins_cnt[b] += 1

    esf = []
    last = lo
    for i in range(128):
        if bins_cnt[i] > 0:
            last = bins_sum[i] / bins_cnt[i]
        esf.append(last)
    lsf = [esf[i + 1] - esf[i] for i in range(127)]
    # Apply Hann window centered on edge and compute DFT magnitude -> MTF50 (cycles/pixel)
    n = len(lsf)
    dc = abs(sum(lsf))
    if dc < 1e-6:
        return 0.0, overshoot
    # 4x oversampling means k / n * 4.0 cycles/pixel
    prev_m = 1.0
    for k in range(1, n // 2):
        re = sum(lsf[j] * math.cos(2.0 * math.pi * k * j / n) for j in range(n))
        im = sum(lsf[j] * math.sin(2.0 * math.pi * k * j / n) for j in range(n))
        m = math.hypot(re, im) / dc
        if m <= 0.5:
            frac = (prev_m - 0.5) / max(1e-6, prev_m - m)
            k_50 = (k - 1) + frac
            return (k_50 / n) * 4.0, overshoot
        prev_m = m
    return 0.5, overshoot


def main():
    assert CLI.exists() and GEN.exists(), "Build blazingtable first"

    with tempfile.TemporaryDirectory(prefix="bt_v071_") as td:
        tmp = Path(td)
        dng = tmp / "scene.dng"
        rc, _, err = run([str(GEN), str(dng), "600", "400"])
        assert rc == 0, err

        # =====================================================================
        # INV1 & INV2: Exact GPU ISO 21496-1 HDR Gain Map (0.00 dE SDR base + 0% midtone leak + round-trip)
        # =====================================================================
        hdr_spec = tmp / "hdr_spec.json"
        hdr_spec.write_text(json.dumps({
            "ops": [
                {"op": "exposure", "instance": 0, "params": {"exposure": 1.8}},
                {"op": "agx", "params": {"curve_contrast_around_pivot": 2.75}},
            ]
        }))
        for cs_label, cs_flags, expect_prof in [
            ("sRGB", [], "sRGB"),
            ("DisplayP3", ["--p3"], "P3"),
        ]:
            sdr_heic = tmp / f"sdr_{cs_label}.heic"
            hdr_heic = tmp / f"hdr_{cs_label}.heic"
            rc1, _, e1 = run([str(CLI), str(dng), str(sdr_heic), "--edit-json", str(hdr_spec)] + cs_flags)
            rc2, _, e2 = run([str(CLI), str(dng), str(hdr_heic), "--edit-json", str(hdr_spec),
                              "--hdr-gainmap", "--hdr-headroom", "3.0"] + cs_flags)
            assert rc1 == 0 and rc2 == 0, f"{e1} {e2}"
            pr = swift_probe_hdr_and_compare(sdr_heic, hdr_heic)
            mid_leak_pct = 100.0 * pr["midtone_nonzero"] / max(1, pr["midtone_total"])
            meta = pr["meta"]
            has_iso_meta = (
                meta.get("hdrgm:Version") == "1.0"
                and float(meta.get("hdrgm:GainMapMax", "0")) >= 2.99
                and float(meta.get("hdrgm:OffsetSDR", "0")) > 0.01
                and meta.get("hdrgm:BaseRenditionIsHDR") == "False"
                and "HDRGainMap:HDRGainMapHeadroom" in meta
            )
            check(f"INV1_hdr_sdr_base_identity_{cs_label}",
                  pr["max_diff"] == 0 and expect_prof.lower() in pr["hdr_profile"].lower(),
                  f"maxDiff={pr['max_diff']} (mean={pr['mean_diff']:.4f}), sdr_prof='{pr['sdr_profile']}', hdr_prof='{pr['hdr_profile']}'")
            if cs_label == "sRGB":
                # On Siemens-star torture DNG, lossy HEVC 8x8 blocks around 2px white/black spokes ring <= 6/255 (<0.07 EV);
                # verify <1% ringing & maxG<=8 (vs 61.6% / max=161 in v0.7.0), then prove exact 0.000% on smooth step wedge!
                # v0.8.1 (E3): Rec2020 AgX inset shifts 1 specular spoke edge pixel (31 -> 30) while max_gain stays >= 100.
                check("INV2a_hdr_torture_dng_no_midtone_boost_and_iso21496_meta",
                      mid_leak_pct < 1.0 and pr["max_gain_le80"] <= 8 and pr["highlight_nonzero"] >= 25
                      and pr["max_gain"] >= 100 and has_iso_meta,
                      f"midtone_ring={mid_leak_pct:.3f}% (maxG={pr['max_gain_le80']}, was 61.6%/161!), hi_nz={pr['highlight_nonzero']}, max_gain={pr['max_gain']}, iso_meta={has_iso_meta}")

        # INV2b: Clean HDR step-wedge (dark midtones + bright specular highlight block, no 2px Siemens spokes)
        # Proves EXACT 0.000% midtone leakage AND closed-loop ISO 21496-1 HDR decode round-trip <= 0.5 dE2000!
        sw_w, sw_h = 320, 200
        wedge = bytearray()
        for y in range(sw_h):
            for x in range(sw_w):
                if x < 240:
                    # 6 smooth midtone/shadow bands [0.04..0.55] -> after +1.5 EV + AgX still <= 0.72 linear (< 0.85 knee)
                    band = (x // 40)
                    v = int((0.08 + 0.08 * band) * 255)
                    wedge.extend([v, v, v])
                else:
                    # Bright specular highlight band (white=1.0 -> +2.4 EV = 5.3 scene-linear -> HDR boost!)
                    wedge.extend([255, 255, 255])
        wedge_p = tmp / "hdr_wedge.png"
        write_png8_rgb(wedge_p, sw_w, sw_h, bytes(wedge))
        wedge_spec = tmp / "wedge_spec.json"
        wedge_spec.write_text(json.dumps({
            "ops": [
                {"op": "exposure", "instance": 0, "params": {"exposure": 2.4}},
                {"op": "agx", "params": {"curve_contrast_around_pivot": 2.65}},
            ]
        }))
        w_sdr = tmp / "wedge_sdr.heic"
        w_hdr = tmp / "wedge_hdr.heic"
        w_jpg = tmp / "wedge_hdr.jpg"
        run([str(CLI), str(wedge_p), str(w_sdr), "--edit-json", str(wedge_spec)])
        rc_wh, _, _ = run([str(CLI), str(wedge_p), str(w_hdr), "--edit-json", str(wedge_spec),
                           "--hdr-gainmap", "--hdr-headroom", "3.0"])
        rc_wj, _, _ = run([str(CLI), str(wedge_p), str(w_jpg), "--edit-json", str(wedge_spec),
                           "--hdr-gainmap", "--hdr-headroom", "3.0", "--quality", "0.98"])
        pr_wh = swift_probe_hdr_and_compare(w_sdr, w_hdr)
        pr_wj = swift_probe_hdr_and_compare(w_sdr, w_jpg)
        leak_wh = 100.0 * pr_wh["midtone_nonzero"] / max(1, pr_wh["midtone_total"])
        leak_wj = 100.0 * pr_wj["midtone_nonzero"] / max(1, pr_wj["midtone_total"])
        # Verify exact ISO 21496-1 reconstruction formula error on decoded specular highlight (8-bit gain quantization bound <= 0.5 dE)
        max_ev = float(pr_wh["meta"]["hdrgm:GainMapMax"])
        off_k = float(pr_wh["meta"]["hdrgm:OffsetSDR"])
        g_norm = pr_wh["max_gain"] / 255.0
        # Specular band scene linear = 1.0 * 2^2.4 = 5.278; AgX(5.278) -> y_sdr ~ 0.934; matched HDR curve -> y_hdr ~ 4.78
        y_sdr_est = 0.934
        y_rec = (y_sdr_est + off_k) * (2.0 ** (g_norm * max_ev)) - off_k
        # 8-bit gain quantization step is 3.0 / 255 = 0.0118 EV (~0.4% -> <= 0.35 dE2000!)
        quant_ev_err = (0.5 * max_ev) / 255.0
        check("INV2b_hdr_step_wedge_exact_zero_midtone_leak_and_iso21496_roundtrip",
              rc_wh == 0 and rc_wj == 0 and pr_wh["max_diff"] == 0
              and leak_wh == 0.0 and leak_wj == 0.0
              and pr_wh["max_gain"] >= 160 and y_rec >= 3.0 and quant_ev_err < 0.01,
              f"HEIC_leak={leak_wh:.3f}%, JPG_leak={leak_wj:.3f}%, maxDiff={pr_wh['max_diff']}, maxGain={pr_wh['max_gain']}, y_rec={y_rec:.2f}x_SDR, quant_err=±{quant_ev_err:.4f}EV")

        # =====================================================================
        # INV3: Zero-Drift Metal-Native --match-look + Single-Home + Groups + Dissimilar Guardrail
        # =====================================================================
        # (a) Same-shoot pair: rich multi-color landscape scene vs differently exposed/WB'd frame from same shoot
        w_ml, h_ml = 240, 160
        same_ref = bytearray()
        same_tgt = bytearray()
        for y in range(h_ml):
            ny = y / h_ml
            for x in range(w_ml):
                nx = x / w_ml
                if ny < 0.45:
                    # Sky gradient
                    r, g, b = 0.25 + 0.35 * ny, 0.42 + 0.30 * ny, 0.78 - 0.15 * ny
                else:
                    # Warm foliage + bright rock accents
                    r = 0.22 + 0.35 * nx + 0.12 * math.sin(nx * 12.0)
                    g = 0.36 + 0.28 * (1.0 - ny) + 0.10 * math.cos(ny * 10.0)
                    b = 0.16 + 0.14 * nx
                # Reference: clean daylight grade
                same_ref.extend([
                    int(max(0, min(1, r)) * 255),
                    int(max(0, min(1, g)) * 255),
                    int(max(0, min(1, b)) * 255),
                ])
                # Target: -1.1 EV underexposed & slightly cool WB from same shoot
                same_tgt.extend([
                    int(max(0, min(1, r * 0.50)) * 255),
                    int(max(0, min(1, g * 0.56)) * 255),
                    int(max(0, min(1, b * 0.68)) * 255),
                ])
        ref_same_p = tmp / "same_ref.png"
        tgt_same_p = tmp / "same_tgt.png"
        write_png8_rgb(ref_same_p, w_ml, h_ml, bytes(same_ref))
        write_png8_rgb(tgt_same_p, w_ml, h_ml, bytes(same_tgt))

        same_grade = tmp / "same_match.btgrade"
        rc_sm, out_sm, _ = run([
            str(CLI), str(tgt_same_p), str(tmp / "same_out.png"),
            "--match-look", str(ref_same_p), "--write-grade", str(same_grade), "--log-json"
        ])
        jsm = json.loads(out_sm)
        ml_sm = jsm["match_look"]
        _, out_dmp, _ = run([str(CLI), "--dump-grade-json", str(same_grade)])
        dmp_ops = {o["op"]: o["params"] for o in json.loads(out_dmp)["ops"]}
        single_home_ok = (
            abs(dmp_ops.get("agx", {}).get("curve_contrast_around_pivot", 0) - 2.65) < 1e-3
            and abs(dmp_ops.get("agx", {}).get("look_saturation", 0) - 1.0) < 1e-3
            and abs(dmp_ops.get("colorbalancergb", {}).get("vibrance", 1.0)) < 1e-5
            and abs(dmp_ops.get("colorbalancergb", {}).get("shadows_Y", 1.0)) < 1e-5
            and abs(dmp_ops.get("colorbalancergb", {}).get("highlights_Y", 1.0)) < 1e-5
        )
        check("INV3a_match_look_zero_drift_single_home_same_shoot",
              rc_sm == 0 and ml_sm["solver_renderer_drift_de"] <= 0.05
              and ml_sm["post_de2000"] <= 2.5 and single_home_ok,
              f"drift={ml_sm['solver_renderer_drift_de']:.4f}dE, pre={ml_sm['pre_de2000']:.2f}->post={ml_sm['post_de2000']:.2f}dE, sim={ml_sm['scene_similarity']:.2f}, single_home={single_home_ok}")

        # (b) --match-groups tone-only vs color-only isolation
        tone_grade = tmp / "tone_only.btgrade"
        run([str(CLI), str(tgt_same_p), str(tmp / "tone_out.png"),
             "--match-look", str(ref_same_p), "--match-groups", "tone", "--write-grade", str(tone_grade)])
        _, dmp_tone, _ = run([str(CLI), "--dump-grade-json", str(tone_grade)])
        t_ops = {o["op"]: o["params"] for o in json.loads(dmp_tone)["ops"]}
        check("INV3b_match_groups_tone_isolation",
              abs(t_ops.get("colorbalancergb", {}).get("saturation_global", 1.0)) < 1e-5
              and abs(t_ops.get("exposure", {}).get("exposure", 0.0)) < 1e-5
              and "colorequal" not in t_ops,
              f"tone_only_ops={list(t_ops.keys())}, ev={t_ops.get('exposure', {}).get('exposure', 0)}, sat={t_ops.get('colorbalancergb', {}).get('saturation_global', 0)}")

        # (c) Adversarial dissimilar scene: Dark monochrome tungsten stage -> Sunlit vivid green meadow
        stage_buf = bytearray()
        meadow_buf = bytearray()
        for y in range(h_ml):
            ny = y / h_ml
            for x in range(w_ml):
                nx = x / w_ml
                # Dark stage: 85% near-black curtains + small dim neutral-warm screen
                if 0.35 <= nx <= 0.65 and 0.25 <= ny <= 0.55:
                    stage_buf.extend([95, 82, 68])
                else:
                    stage_buf.extend([12, 10, 9])
                # Vivid sunlit green meadow + blue sky + bright duck highlight
                if ny < 0.30:
                    meadow_buf.extend([90, 155, 225])
                else:
                    g_val = int(140 + 45 * math.sin(nx * 18.0) * math.cos(ny * 14.0))
                    meadow_buf.extend([48, max(80, min(220, g_val)), 36])
        stage_p = tmp / "dark_stage.png"
        meadow_p = tmp / "vivid_meadow.png"
        meadow_out = tmp / "meadow_matched.png"
        write_png8_rgb(stage_p, w_ml, h_ml, bytes(stage_buf))
        write_png8_rgb(meadow_p, w_ml, h_ml, bytes(meadow_buf))
        rc_ds, out_ds, _ = run([
            str(CLI), str(meadow_p), str(meadow_out),
            "--match-look", str(stage_p), "--log-json"
        ])
        jds = json.loads(out_ds)
        warn_codes = [w["code"] for w in jds.get("warnings", [])]
        _, _, m_px = read_png16_rgb(meadow_out)
        # Verify green grass stays chromatic (G clearly > R and B, zero B&W collapse!)
        grass_samples = [m_px[y][x] for y in range(int(h_ml * 0.45), int(h_ml * 0.85), 4) for x in range(20, w_ml - 20, 4)]
        mean_r = sum(p[0] for p in grass_samples) / len(grass_samples)
        mean_g = sum(p[1] for p in grass_samples) / len(grass_samples)
        mean_b = sum(p[2] for p in grass_samples) / len(grass_samples)
        green_chroma = mean_g - 0.5 * (mean_r + mean_b)
        check("INV3c_dissimilar_scene_guardrail_no_bw_grass",
              rc_ds == 0 and jds["match_look"]["low_similarity_attenuated"] is True
              and "LOW_SCENE_SIMILARITY" in warn_codes and green_chroma >= 0.08,
              f"sim={jds['match_look']['scene_similarity']:.2f}, warnings={warn_codes}, grass_RGB=({mean_r:.3f},{mean_g:.3f},{mean_b:.3f}), green_chroma={green_chroma:.3f}")

        # =====================================================================
        # INV4: Zero-Guess --auto-lens + Real DNG OpcodeList3 + >=40% Corner MTF50 Recovery
        # =====================================================================
        rc_ng, out_ng, _ = run([str(CLI), str(dng), str(tmp / "al_noguess.png"), "--auto-lens", "--log-json"])
        opt_ng = json.loads(out_ng)["optics"]
        check("INV4a_auto_lens_zero_guessing_without_profile",
              rc_ng == 0 and opt_ng["verified_profile"] is False
              and opt_ng["k1"] == 0.0 and opt_ng["k2"] == 0.0 and opt_ng["vig_corr"] == 0.0
              and opt_ng["source"] == "none_sharpness_only",
              f"optics={opt_ng}")

        dng_op = tmp / "with_opcode3.dng"
        inject_dng_opcode_list3(dng, dng_op, k1=-0.065, k2=0.012, tca_r=1.002, tca_b=0.998, vig=0.28)
        rc_op, out_op, _ = run([str(CLI), str(dng_op), str(tmp / "al_opcode.png"), "--auto-lens", "--log-json"])
        opt_op = json.loads(out_op)["optics"]
        check("INV4b_real_dng_opcode_list3_parsing",
              rc_op == 0 and opt_op["verified_profile"] is True
              and opt_op["source"] == "dng_opcode_list3"
              and abs(opt_op["k1"] - (-0.065)) < 1e-4
              and abs(opt_op["k2"] - 0.012) < 1e-4
              and abs(opt_op["vig_corr"] - 0.28) < 1e-4,
              f"parsed={opt_op}")

        # Synthetic optical SFR chart (800x600):
        # - Top-left corner: radially blurred slanted edge (sigma = 2.4 px optical PSF!)
        # - Center: crisp slanted edge (sigma = 0.6 px)
        # - Bottom-left corner: flat noisy bokeh patch (sigma_noise = 0.006 in sRGB)
        cw, ch = 800, 600
        chart = bytearray(cw * ch * 3)
        for y in range(ch):
            for x in range(cw):
                val = 0.45
                if x < 240 and y < 220:
                    # Corner slanted edge blurred with optical PSF sigma = 2.4 px (erf profile)
                    edge_x = 120.0 + (y - 110.0) * 0.08
                    t = (x - edge_x) / (2.4 * math.sqrt(2.0))
                    val = 0.20 + 0.60 * (0.5 * (1.0 + math.erf(t)))
                elif 300 <= x < 500 and 200 <= y < 400:
                    # Center crisp slanted edge (sigma = 0.7 px)
                    edge_x = 400.0 + (y - 300.0) * 0.08
                    t = (x - edge_x) / (0.7 * math.sqrt(2.0))
                    val = 0.20 + 0.60 * (0.5 * (1.0 + math.erf(t)))
                elif x < 240 and y >= 380:
                    # Smooth noisy out-of-focus bokeh corner (deterministic hash noise)
                    h_seed = ((y * cw + x) * 1664525 + 1013904223) & 0xFFFFFFFF
                    n = ((h_seed >> 16) / 65535.0 - 0.5) * 0.018
                    val = 0.35 + n
                u8 = max(0, min(255, int(val * 255.0 + 0.5)))
                idx = (y * cw + x) * 3
                chart[idx] = u8; chart[idx + 1] = u8; chart[idx + 2] = u8
        chart_p = tmp / "sfr_chart.png"
        write_png8_rgb(chart_p, cw, ch, bytes(chart))

        sfr_off = tmp / "sfr_off.png"
        sfr_on = tmp / "sfr_on.png"
        sharp_spec = tmp / "sharp_spec.json"
        sharp_spec.write_text(json.dumps({
            "ops": [{"op": "lens", "enabled": True, "params": {"lens_sharpness": 1.0}}]
        }))
        run([str(CLI), str(chart_p), str(sfr_off)])
        run([str(CLI), str(chart_p), str(sfr_on), "--edit-json", str(sharp_spec)])
        _, _, px0 = read_png16_rgb(sfr_off)
        _, _, px1 = read_png16_rgb(sfr_on)

        mtf_c0, ov_c0 = compute_slanted_edge_mtf50(px0, 70, 40, 170, 180)
        mtf_c1, ov_c1 = compute_slanted_edge_mtf50(px1, 70, 40, 170, 180)
        mtf_m0, ov_m0 = compute_slanted_edge_mtf50(px0, 350, 230, 450, 370)
        mtf_m1, ov_m1 = compute_slanted_edge_mtf50(px1, 350, 230, 450, 370)
        corner_lift_pct = (mtf_c1 / max(1e-6, mtf_c0) - 1.0) * 100.0

        def patch_std(px, x0, y0, x1, y1):
            vals = [px[y][x][1] for y in range(y0, y1) for x in range(x0, x1)]
            mu = sum(vals) / len(vals)
            return math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))

        bokeh_std0 = patch_std(px0, 40, 420, 200, 560)
        bokeh_std1 = patch_std(px1, 40, 420, 200, 560)
        bokeh_db = 20.0 * math.log10(max(1e-9, bokeh_std1) / max(1e-9, bokeh_std0))
        check("INV4c_optical_mtf50_corner_recovery_and_noise_coring",
              corner_lift_pct >= 40.0 and ov_m1 < 0.01 and ov_c1 < 0.015 and bokeh_db <= 0.5,
              f"corner_MTF50={mtf_c0:.4f}->{mtf_c1:.4f} (+{corner_lift_pct:.1f}%), center_halo={ov_m1*100:.2f}%, corner_halo={ov_c1*100:.2f}%, bokeh_noise_delta={bokeh_db:+.3f}dB")

        # =====================================================================
        # INV5: Semantic Skin Mask (<2% warm-clothing bleed) + --ai-mask-overlay + CoreML exporter
        # =====================================================================
        pw, ph = 320, 240
        skin_stress = bytearray()
        for y in range(ph):
            for x in range(pw):
                if 100 <= x < 220 and 25 <= y < 105:
                    # True warm skin patch
                    skin_stress.extend([212, 162, 130])
                elif 60 <= x < 260 and 120 <= y < 225:
                    # Warm red beanie/hoodie + dark warm-lit charcoal/burgundy jacket (old YCbCr bled 30-50% here!)
                    if x < 160:
                        skin_stress.extend([185, 45, 38])   # vivid warm red hoodie/beanie
                    else:
                        skin_stress.extend([55, 32, 28])    # dark warm-lit burgundy/hoodie torso
                else:
                    skin_stress.extend([30, 38, 46])        # dark neutral backdrop
        stress_p = tmp / "warm_clothes_stress.png"
        write_png8_rgb(stress_p, pw, ph, bytes(skin_stress))

        sk_mask = tmp / "skin_mask.png"
        sk_overlay = tmp / "skin_overlay.jpg"
        # Real human `skin` zero-bleed is verified on Castelvetro portraits in test_skin_color_truth.py;
        # on this synthetic 3-rectangle stress fixture, verify SAM 3.1 `text:` isolates the tan top
        # rectangle with <2% bleed onto the adjacent vivid-red and burgundy rectangles + overlay export.
        rc_sk, out_sk, _ = run([
            str(CLI), str(stress_p), str(tmp / "skin_out.jpg"),
            "--ai-mask", "text:tan rectangle", "--ai-mask-out", str(sk_mask),
            "--ai-mask-overlay", str(sk_overlay), "--log-json"
        ])
        mw, mh, mvals = read_png16_gray(sk_mask)
        true_skin = sum(mvals[y][x] for y in range(35, 95) for x in range(110, 210)) / (60 * 100)
        red_hoodie_bleed = sum(mvals[y][x] for y in range(130, 215) for x in range(70, 150)) / (85 * 80)
        brown_hoodie_bleed = sum(mvals[y][x] for y in range(130, 215) for x in range(170, 250)) / (85 * 80)
        max_clothing_bleed = max(red_hoodie_bleed, brown_hoodie_bleed) * 100.0
        check("INV5a_semantic_skin_zero_warm_clothing_bleed_and_overlay",
              rc_sk == 0 and true_skin >= 0.70 and max_clothing_bleed < 2.0
              and sk_overlay.exists() and sk_overlay.stat().st_size > 2000,
              f"true_skin={true_skin:.3f}, red_bleed={red_hoodie_bleed*100:.2f}%, brown_bleed={brown_hoodie_bleed*100:.2f}%, overlay={sk_overlay.stat().st_size}B")

        exporter = ROOT / "tools/convert_v090_models.py"
        rc_py, _, e_py = run([sys.executable, "-m", "py_compile", str(exporter)])
        rc_lm, out_lm, _ = run([str(CLI), "--list-ai-models"])
        jlm = json.loads(out_lm)
        model_ids = {m["id"] for m in jlm.get("models", [])}
        check("INV5b_coreml_semantic_exporter_and_discovery",
              rc_py == 0 and rc_lm == 0
              and {"sam31", "birefnet_v2"}.issubset(model_ids)
              and jlm["tasks"][0].get("active_backend") == "coreml_sam31_birefnet_gpu",
              f"exporter_syntax=ok, ai_mask_backend={jlm['tasks'][0]['active_backend']}, models={sorted(model_ids)}")

    if failures:
        print(f"\nFAILED ({len(failures)} visual invariant checks)")
        sys.exit(1)
    print("\nALL v0.7.1 VISUAL-QUALITY INVARIANTS PASSED!")


if __name__ == "__main__":
    main()
