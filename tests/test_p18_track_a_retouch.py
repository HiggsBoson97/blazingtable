#!/usr/bin/env python3
"""P18 Track A - non-destructive pro retouch & cross-photo sensor dust radar.

Proves, on real Metal 4 FP32 renders of synthetic DNG fixtures:

  * heal      removes a dark dust spot off a smooth gradient with a dramatically
              lower residual than the untouched frame and no hard seam ring;
  * clone     copies texture from (src_x, src_y) with opacity + cosine feather
              honoured;
  * remove    on-device PatchMatch object removal removes an occluding object
              against a textured background, lowering the residual against the
              clean frame, and replays 0-LSB identically from .btgrade and from
              its canonical JSON dump;
  * sensor    space spots land on the same physical sensor pixels across EXIF
              orientations 1 / 3 / 6 / 8 and cropped views;
  * dust radar (CLI dust-detect + Studio RPC dust.detect) finds 3 injected fixed
              sensor dust spots in a moving-scene 8-frame shoot with high
              precision/recall, reports zero false positives on the dust-free
              control shoot, writes valid non-destructive .btgrade sidecars and
              rendering with those sidecars removes the dust.
"""
from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import btio  # noqa: E402

PASS, FAIL = 0, 0
CLI = str(btio.CLI)

BLACK, WHITE = 512, 16383


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"[PASS] {name}" + (f": {detail}" if detail else ""), flush=True)
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f": {detail}" if detail else ""), flush=True)


# ---------------------------------------------------------------------------
# Minimal spec-compliant uncompressed 16-bit RGGB DNG fixture writer
# ---------------------------------------------------------------------------
def _u16(tag, vals):
    return (tag, 3, struct.pack(f"<{len(vals)}H", *vals))


def _u32(tag, vals):
    return (tag, 4, struct.pack(f"<{len(vals)}I", *vals))


def _rat(tag, pairs):
    return (tag, 5, b"".join(struct.pack("<II", n, d) for n, d in pairs))


def _srat(tag, pairs):
    return (tag, 10, b"".join(struct.pack("<ii", n, d) for n, d in pairs))


def _ascii(tag, s):
    return (tag, 2, s.encode() + b"\0")


def _bytes_(tag, bs):
    return (tag, 1, bytes(bs))


def write_dng(path: Path, w: int, h: int, rows, orientation: int = 1) -> Path:
    raw = bytearray()
    for y in range(h):
        raw += struct.pack(f"<{w}H", *rows[y])
    entries = [
        _u32(254, [0]), _u32(256, [w]), _u32(257, [h]),
        _u16(258, [16]), _u16(259, [1]), _u16(262, [32803]),
        _ascii(271, "DustLab"), _ascii(272, "SyntheticSensor"),
        _u32(273, [0]),
        _u16(274, [orientation]), _u16(277, [1]),
        _u32(278, [h]), _u32(279, [len(raw)]),
        _u16(284, [1]), _ascii(305, "blazingtable p18 track a fixture"),
        _u16(33421, [2, 2]), _bytes_(33422, [0, 1, 1, 2]),
        _u16(34855, [100]),
        _bytes_(50706, [1, 4, 0, 0]), _bytes_(50707, [1, 1, 0, 0]),
        _ascii(50708, "DustLab SyntheticSensor"),
        _u16(50713, [2, 2]),
        _u32(50714, [BLACK, BLACK, BLACK, BLACK]),
        _u32(50717, [WHITE]),
        _rat(50718, [(1, 1), (1, 1)]),
        _rat(50719, [(0, 1), (0, 1)]),
        _rat(50720, [(w, 1), (h, 1)]),
        _u32(50829, [0, 0, h, w]),
        _srat(50721, [(16203, 10000), (-7686, 10000), (-2493, 10000),
                      (-9689, 10000), (18758, 10000), (415, 10000),
                      (348, 10000), (-1275, 10000), (6606, 10000)]),
        _rat(50728, [(500, 1000), (1000, 1000), (625, 1000)]),
        _srat(50730, [(0, 1)]),
        _u16(50778, [21]),
    ]
    entries.sort(key=lambda e: e[0])
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 10: 4}
    ifd_offset = 8
    ifd_size = 2 + len(entries) * 12 + 4
    ext, cursor = {}, ifd_offset + ifd_size
    for tag, typ, data in entries:
        if len(data) > 4:
            cursor = (cursor + 3) & ~3
            ext[tag] = (cursor, data)
            cursor += len(data)
    strip = (cursor + 4095) & ~4095
    patched = [(t, ty, struct.pack("<I", strip) if t == 273 else d) for t, ty, d in entries]
    hdr = bytearray(strip)
    hdr[0:8] = b"II" + struct.pack("<HI", 42, ifd_offset)
    pos = ifd_offset
    hdr[pos:pos + 2] = struct.pack("<H", len(patched))
    pos += 2
    for tag, typ, data in patched:
        hdr[pos:pos + 2] = struct.pack("<H", tag)
        hdr[pos + 2:pos + 4] = struct.pack("<H", typ)
        hdr[pos + 4:pos + 8] = struct.pack("<I", len(data) // size[typ])
        if len(data) <= 4:
            hdr[pos + 8:pos + 8 + len(data)] = data
        else:
            hdr[pos + 8:pos + 12] = struct.pack("<I", ext[tag][0])
        pos += 12
    for tag, (off, data) in ext.items():
        hdr[off:off + len(data)] = data
    Path(path).write_bytes(bytes(hdr) + bytes(raw))
    return Path(path)


def make_rows(w: int, h: int, fn):
    rows = []
    for y in range(h):
        row = []
        for x in range(w):
            v = max(0.0, min(1.0, fn(x, y, w, h)))
            dn = int(round(BLACK + v * (WHITE - BLACK)))
            row.append(max(BLACK, min(WHITE, dn)))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Render + image measurement helpers
# ---------------------------------------------------------------------------
def render_ops(src: Path, out: Path, ops, extra=()) -> tuple[int, str]:
    spec = Path(str(out) + ".spec.json")
    btio.write_edit_json(spec, ops)
    cmd = [CLI, "render", str(src), str(out), "--edit-json", str(spec),
           "--overwrite", "--no-grade-autoload", *extra]
    rc, so, se, _ = btio.run(cmd, timeout=600)
    return rc, so + se


def render_grade(src: Path, grade: Path, out: Path) -> tuple[int, str]:
    cmd = [CLI, "render", str(src), str(grade), str(out), "--overwrite", "--no-grade-autoload"]
    rc, so, se, _ = btio.run(cmd, timeout=600)
    return rc, so + se


def last_json_log(text: str) -> dict:
    for ln in reversed(text.splitlines()):
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            try:
                return json.loads(ln)
            except ValueError:
                continue
    return {}


def luma_grid(png: Path):
    w, h, ch, s = btio.png_pixels16(png)
    grid = [[0.0] * w for _ in range(h)]
    for y in range(h):
        base = y * w * ch
        row = grid[y]
        for x in range(w):
            i = base + x * ch
            row[x] = (0.2126 * s[i] + 0.7152 * s[i + 1] + 0.0722 * s[i + 2]) / 65535.0
    return w, h, grid


def fit_plane(w, h, grid, cx, cy, r_in, r_out):
    """Least-squares plane a + bx + cy over the annulus r_in..r_out around (cx, cy)."""
    sx = sy = sxx = sxy = syy = sv = sxv = syv = 0.0
    n = 0
    for y in range(max(0, int(cy - r_out) - 1), min(h, int(cy + r_out) + 2)):
        for x in range(max(0, int(cx - r_out) - 1), min(w, int(cx + r_out) + 2)):
            d = math.hypot(x - cx, y - cy)
            if d < r_in or d > r_out:
                continue
            v = grid[y][x]
            sx += x; sy += y; sv += v
            sxx += x * x; sxy += x * y; syy += y * y
            sxv += x * v; syv += y * v
            n += 1
    if n < 8:
        return None
    m = [[float(n), sx, sy], [sx, sxx, sxy], [sy, sxy, syy]]
    rhs = [sv, sxv, syv]
    for i in range(3):
        p = max(range(i, 3), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        rhs[i], rhs[p] = rhs[p], rhs[i]
        if abs(m[i][i]) < 1e-9:
            return None
        for r in range(i + 1, 3):
            f = m[r][i] / m[i][i]
            for c in range(i, 3):
                m[r][c] -= f * m[i][c]
            rhs[r] -= f * rhs[i]
    a = [0.0, 0.0, 0.0]
    for i in range(2, -1, -1):
        s = rhs[i] - sum(m[i][c] * a[c] for c in range(i + 1, 3))
        a[i] = s / m[i][i]
    return lambda x, y: a[0] + a[1] * x + a[2] * y


def disc_residual(w, h, grid, cx, cy, radius, plane):
    acc, n = 0.0, 0
    for y in range(max(0, int(cy - radius)), min(h, int(cy + radius) + 1)):
        for x in range(max(0, int(cx - radius)), min(w, int(cx + radius) + 1)):
            if math.hypot(x - cx, y - cy) > radius:
                continue
            d = grid[y][x] - plane(x, y)
            acc += d * d
            n += 1
    return math.sqrt(acc / max(n, 1))


def ring_max_dev(w, h, grid, cx, cy, r0, r1, plane):
    worst = 0.0
    for y in range(max(0, int(cy - r1) - 1), min(h, int(cy + r1) + 2)):
        for x in range(max(0, int(cx - r1) - 1), min(w, int(cx + r1) + 2)):
            d = math.hypot(x - cx, y - cy)
            if d < r0 or d > r1:
                continue
            worst = max(worst, abs(grid[y][x] - plane(x, y)))
    return worst


def diff_centroid(w, h, a, b, thr=0.01):
    n = 0
    sx = sy = 0.0
    for y in range(h):
        for x in range(w):
            if abs(a[y][x] - b[y][x]) > thr:
                n += 1
                sx += x
                sy += y
    if n == 0:
        return None, 0
    return (sx / n, sy / n), n


# ---------------------------------------------------------------------------
# 1. heal — seamless gradient-domain dust removal
# ---------------------------------------------------------------------------
def test_heal_seamless(td: Path) -> None:
    w, h = 320, 240
    cx, cy = 150.0, 122.0
    sigma = 7.0
    depth = 0.40

    def scene(x, y, ww, hh):
        base = 0.28 + 0.42 * (x / (ww - 1)) + 0.10 * (y / (hh - 1))
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        return base * (1.0 - depth * math.exp(-d2 / (2.0 * sigma * sigma)))

    src = write_dng(td / "heal.dng", w, h, make_rows(w, h, scene))
    base_png, heal_png = td / "heal_base.png", td / "heal_out.png"
    rc, log = render_ops(src, base_png, [], ["--log-json"])
    check("T1_heal_baseline_renders", rc == 0, log[-200:])
    radius_norm = 0.07
    rc, log = render_ops(src, heal_png, [{"op": "retouch", "params": {"spots": [{
        "kind": "heal", "x": cx / w, "y": cy / h, "src_x": cx / w, "src_y": (cy + 70) / h,
        "radius": radius_norm, "feather": 0.35, "opacity": 1.0, "space": "upright"}]}}],
        ["--log-json"])
    audit = last_json_log(log).get("audit", {}) if rc == 0 else {}
    check("T1_heal_renders_zero_nan_inf",
          rc == 0 and audit.get("nan_count") == 0 and audit.get("inf_count") == 0, str(audit))
    w0, h0, gb = luma_grid(base_png)
    w1, h1, gh = luma_grid(heal_png)
    R = radius_norm * min(w, h)
    plane_b = fit_plane(w0, h0, gb, cx, cy, 1.35 * R, 2.2 * R)
    plane_h = fit_plane(w1, h1, gh, cx, cy, 1.35 * R, 2.2 * R)
    err_b = disc_residual(w0, h0, gb, cx, cy, 0.9 * R, plane_b)
    err_h = disc_residual(w1, h1, gh, cx, cy, 0.9 * R, plane_h)
    check("T1_heal_spot_exists_in_baseline", err_b > 0.02, f"baseline residual={err_b:.4f}")
    check("T1_heal_reduces_residual_dramatically", err_h < 0.25 * err_b,
          f"heal={err_h:.4f} baseline={err_b:.4f} ratio={err_h / max(err_b, 1e-9):.3f}")
    seam = ring_max_dev(w1, h1, gh, cx, cy, 0.92 * R, 1.25 * R, plane_h)
    seam_base = ring_max_dev(w0, h0, gb, cx, cy, 0.92 * R, 1.25 * R, plane_b)
    check("T1_heal_no_seam_ring", seam <= 0.02 and seam <= max(2.0 * seam_base, 0.02),
          f"heal ring={seam:.4f} baseline ring={seam_base:.4f}")


# ---------------------------------------------------------------------------
# 2. clone — offset stamp with opacity + cosine feather
# ---------------------------------------------------------------------------
def test_clone(td: Path) -> None:
    w, h = 320, 240

    def scene(x, y, ww, hh):
        return 0.62 if x > 0.62 * ww else 0.22

    src = write_dng(td / "clone.dng", w, h, make_rows(w, h, scene))
    base_png = td / "clone_base.png"
    rc, log = render_ops(src, base_png, [])
    check("T2_clone_baseline_renders", rc == 0, log[-200:])
    _, _, gb = luma_grid(base_png)
    tx, ty = 0.30 * w, 0.50 * h
    sx, sy = 0.80 * w, 0.50 * h
    R = 0.06 * min(w, h)
    centres, edge, outside = {}, {}, {}
    for op in (0.4, 0.8):
        out = td / f"clone_{int(op * 10)}.png"
        rc, log = render_ops(src, out, [{"op": "retouch", "params": {"spots": [{
            "kind": "clone", "x": tx / w, "y": ty / h, "src_x": sx / w, "src_y": sy / h,
            "radius": 0.06, "feather": 0.4, "opacity": op, "space": "upright"}]}}])
        check(f"T2_clone_renders_opacity_{op}", rc == 0, log[-200:])
        _, _, gc = luma_grid(out)
        centres[op] = abs(gc[int(ty)][int(tx)] - gb[int(ty)][int(tx)])
        ex, ey = int(tx + 0.88 * R), int(ty)
        edge[op] = abs(gc[ey][ex] - gb[ey][ex])
        ox, oy = int(tx + 1.6 * R), int(ty)
        outside[op] = abs(gc[oy][ox] - gb[oy][ox])
    check("T2_clone_copies_source_texture", centres[0.8] > 0.10, f"centre delta={centres[0.8]:.4f}")
    ratio = centres[0.8] / max(centres[0.4], 1e-6)
    check("T2_clone_opacity_scales_linearly", 1.4 <= ratio <= 2.6, f"delta ratio={ratio:.2f}")
    check("T2_clone_feather_rolls_off", edge[0.8] < 0.35 * centres[0.8],
          f"edge delta={edge[0.8]:.4f} centre={centres[0.8]:.4f}")
    check("T2_clone_leaves_outside_untouched", outside[0.8] < 0.004,
          f"outside delta={outside[0.8]:.5f}")


# ---------------------------------------------------------------------------
# 3. remove — deterministic on-device Metal PatchMatch
# ---------------------------------------------------------------------------
def test_remove(td: Path) -> None:
    w, h = 320, 240
    cx, cy = 160.0, 120.0
    half = 9

    def background(x, y, ww, hh):
        return 0.34 + 0.09 * math.sin(2.0 * math.pi * x / 18.0) + 0.06 * (y / (hh - 1))

    def occluded(x, y, ww, hh):
        if abs(x - cx) <= half and abs(y - cy) <= half:
            return 0.88
        return background(x, y, ww, hh)

    clean = write_dng(td / "clean.dng", w, h, make_rows(w, h, background))
    src = write_dng(td / "remove.dng", w, h, make_rows(w, h, occluded))
    clean_png, base_png, out_png = td / "rm_clean.png", td / "rm_base.png", td / "rm_out.png"
    rc, log = render_ops(clean, clean_png, [])
    check("T3_remove_clean_reference_renders", rc == 0, log[-200:])
    rc, log = render_ops(src, base_png, [])
    check("T3_remove_baseline_renders", rc == 0, log[-200:])
    spot = {"kind": "remove", "x": cx / w, "y": cy / h, "src_x": cx / w, "src_y": cy / h,
            "radius": 0.062, "feather": 0.3, "opacity": 1.0, "space": "upright"}
    recipe = [{"op": "retouch", "params": {"patchmatch_iters": 6, "spots": [spot]}}]
    grade = td / "remove.btgrade"
    rc, log = render_ops(src, out_png, recipe, ["--write-grade", str(grade), "--log-json"])
    audit = last_json_log(log).get("audit", {}) if rc == 0 else {}
    check("T3_remove_renders_zero_nan_inf",
          rc == 0 and audit.get("nan_count") == 0 and audit.get("inf_count") == 0, str(audit))
    _, _, gc = luma_grid(clean_png)
    _, _, gb = luma_grid(base_png)
    _, _, go = luma_grid(out_png)

    def rms_region(grid, radius):
        acc, n = 0.0, 0
        for y in range(int(cy - radius), int(cy + radius) + 1):
            for x in range(int(cx - radius), int(cx + radius) + 1):
                if abs(x - cx) <= radius and abs(y - cy) <= radius:
                    d = grid[y][x] - gc[y][x]
                    acc += d * d
                    n += 1
        return math.sqrt(acc / max(n, 1))

    res_b = rms_region(gb, half + 2)
    res_o = rms_region(go, half + 2)
    check("T3_remove_occluder_present", res_b > 0.05, f"baseline residual={res_b:.4f}")
    check("T3_remove_reduces_residual", res_o < 0.55 * res_b,
          f"remove={res_o:.4f} baseline={res_b:.4f} ratio={res_o / max(res_b, 1e-9):.3f}")
    replay_png = td / "rm_replay.png"
    rc2, log2 = render_grade(src, grade, replay_png)
    same = rc2 == 0 and btio.png_signature(out_png) == btio.png_signature(replay_png)
    check("T3_remove_btgrade_replay_0lsb", same, log2[-200:])
    rc3, dump_out, dump_err, _ = btio.run([CLI, "render", "--dump-grade-json", str(grade)], timeout=120)
    ops = json.loads(dump_out)["ops"] if rc3 == 0 else []
    canon = td / "rm_canonical.png"
    rc4, log4 = render_ops(src, canon, ops)
    same2 = rc3 == 0 and rc4 == 0 and btio.png_signature(out_png) == btio.png_signature(canon)
    check("T3_remove_canonical_json_recompile_0lsb", same2, (dump_err + log4)[-200:])


# ---------------------------------------------------------------------------
# 4. sensor-space spots align across EXIF 1/3/6/8 and crops
# ---------------------------------------------------------------------------
def _sensor_to_upright(sx, sy, exif):
    if exif == 3:
        return 1.0 - sx, 1.0 - sy
    if exif == 6:
        return 1.0 - sy, sx
    if exif == 8:
        return sy, 1.0 - sx
    return sx, sy


def test_sensor_space_alignment(td: Path) -> None:
    w, h = 320, 240

    def scene(x, y, ww, hh):
        return 0.26 + 0.46 * (x / (ww - 1)) + 0.18 * (y / (hh - 1))

    src = write_dng(td / "sensor_align.dng", w, h, make_rows(w, h, scene))
    sx, sy = 0.35, 0.62
    radius = 0.06
    cases = [(0, 1, (w, h)), (3, 3, (w, h)), (5, 8, (h, w)), (6, 6, (h, w))]
    for orient, exif, (ow, oh) in cases:
        flip_op = [{"op": "flip", "params": {"orientation": orient}}]
        base_png = td / f"sa_{exif}_base.png"
        out_png = td / f"sa_{exif}_out.png"
        rc, log = render_ops(src, base_png, flip_op)
        check(f"T4_sensor_exif{exif}_baseline_renders", rc == 0, log[-200:])
        rc, log = render_ops(src, out_png, flip_op + [{"op": "retouch", "params": {"spots": [{
            "kind": "clone", "x": sx, "y": sy, "src_x": sx, "src_y": sy + 0.22,
            "radius": radius, "feather": 0.3, "opacity": 1.0, "space": "sensor"}]}}])
        check(f"T4_sensor_exif{exif}_renders", rc == 0, log[-200:])
        bw, bh, gb = luma_grid(base_png)
        rw, rh, go = luma_grid(out_png)
        check(f"T4_sensor_exif{exif}_output_dims", (rw, rh) == (ow, oh), f"got {(rw, rh)}")
        cen, n = diff_centroid(rw, rh, gb, go, thr=0.006)
        ux, uy = _sensor_to_upright(sx, sy, exif)
        px, py = ux * ow, uy * oh
        err = math.hypot(cen[0] - px, cen[1] - py) if cen else 1e9
        check(f"T4_sensor_exif{exif}_centroid_aligns", err <= 3.0,
              f"centroid={cen} predicted=({px:.1f}, {py:.1f}) err={err:.2f}")
        R = radius * min(w, h)
        area_expect = math.pi * (R * 0.75) ** 2
        check(f"T4_sensor_exif{exif}_disc_area", area_expect * 0.35 <= n <= area_expect * 3.0,
              f"changed={n} expected~{area_expect:.0f}")

    crop = {"op": "crop", "params": {"cx": 0.25, "cy": 0.25, "cw": 0.75, "ch": 0.75}}
    base_png, out_png = td / "sa_crop_base.png", td / "sa_crop_out.png"
    rc, log = render_ops(src, base_png, [crop])
    check("T4_crop_baseline_renders", rc == 0, log[-200:])
    csx, csy = 0.60, 0.40
    rc, log = render_ops(src, out_png, [crop, {"op": "retouch", "params": {"spots": [{
        "kind": "clone", "x": csx, "y": csy, "src_x": csx, "src_y": csy + 0.2,
        "radius": 0.08, "feather": 0.3, "opacity": 1.0, "space": "sensor"}]}}])
    check("T4_crop_renders", rc == 0, log[-200:])
    bw, bh, gb = luma_grid(base_png)
    rw, rh, go = luma_grid(out_png)
    check("T4_crop_output_dims", (rw, rh) == (160, 120), f"got {(rw, rh)}")
    cen, n = diff_centroid(rw, rh, gb, go, thr=0.006)
    px, py = (csx - 0.25) / 0.5 * rw, (csy - 0.25) / 0.5 * rh
    err = math.hypot(cen[0] - px, cen[1] - py) if cen else 1e9
    check("T4_crop_centroid_aligns", err <= 3.0,
          f"centroid={cen} predicted=({px:.1f}, {py:.1f}) err={err:.2f}")


# ---------------------------------------------------------------------------
# 5. Cross-photo sensor dust radar (CLI + Studio RPC)
# ---------------------------------------------------------------------------
DUST_SPOTS = [(0.25, 0.30), (0.62, 0.40), (0.45, 0.78)]


def _shoot_scene(frame_index: int, w: int, h: int, with_dust: bool):
    """Low-texture scene that keeps moving between frames + fixed dust."""
    sigma = 0.006 * min(w, h)
    depth = 0.45

    def fn(x, y, ww, hh):
        v = 0.42 + 0.10 * math.sin(2.0 * math.pi * (x / ww + 0.13 * frame_index))
        v += 0.07 * math.cos(2.0 * math.pi * (y / hh) + 0.21 * frame_index)
        bx = ww * (0.15 + 0.10 * frame_index)
        by = hh * (0.70 - 0.04 * frame_index)
        if abs(x - bx) < 0.08 * ww and abs(y - by) < 0.10 * hh:
            v = 0.80
        if with_dust:
            for (sx, sy) in DUST_SPOTS:
                d2 = (x - sx * ww) ** 2 + (y - sy * hh) ** 2
                v *= 1.0 - depth * math.exp(-d2 / (2.0 * sigma * sigma))
        return v

    return fn


def test_dust_radar(td: Path) -> None:
    w, h = 512, 384
    shoot_dir = td / "shoot"
    clean_dir = td / "clean"
    grades_dir = td / "grades"
    for d in (shoot_dir, clean_dir):
        d.mkdir(parents=True, exist_ok=True)
    for i in range(8):
        write_dng(shoot_dir / f"frame_{i:02d}.dng", w, h,
                  make_rows(w, h, _shoot_scene(i, w, h, True)))
        write_dng(clean_dir / f"frame_{i:02d}.dng", w, h,
                  make_rows(w, h, _shoot_scene(i, w, h, False)))
    before = sorted(p.name for p in shoot_dir.iterdir())

    rc, so, se, _ = btio.run([CLI, "dust-detect", str(shoot_dir), "--min-frames", "3",
                              "--sensitivity", "0.5", "--write-grades", str(grades_dir), "--json"],
                             timeout=900)
    check("T5_dust_detect_cli_exit0", rc == 0, se[-300:])
    rep = json.loads(so) if rc == 0 else {}
    check("T5_dust_detect_report_ok", bool(rep.get("ok")) and rep.get("frames_used", 0) >= 3,
          f"frames_used={rep.get('frames_used')} considered={rep.get('frames_considered')}")
    spots = rep.get("spots", [])
    check("T5_dust_detect_finds_some_spots", len(spots) >= 3, f"n={len(spots)}")
    matched = 0
    for (sx, sy) in DUST_SPOTS:
        best = min(spots, key=lambda s: math.hypot((s["x"] - sx) * w, (s["y"] - sy) * h)) if spots else None
        if best and math.hypot((best["x"] - sx) * w, (best["y"] - sy) * h) <= 20.0:
            matched += 1
    check("T5_dust_detect_recall_1.0", matched == len(DUST_SPOTS),
          f"matched {matched}/{len(DUST_SPOTS)} spots={[(round(s['x'], 3), round(s['y'], 3)) for s in spots][:6]}")
    stray = []
    for s in spots:
        dmin = min(math.hypot((s["x"] - sx) * w, (s["y"] - sy) * h) for (sx, sy) in DUST_SPOTS)
        if dmin > 34.0:
            stray.append((round(s["x"], 3), round(s["y"], 3), round(dmin, 1)))
    check("T5_dust_detect_precision_zero_false_positives", not stray, repr(stray[:4]))
    check("T5_dust_detect_spots_are_sensor_heal",
          all(s.get("kind") == "heal" and s.get("space") == "sensor" and
              0.0 < s.get("radius", 0.0) <= 0.5 and s.get("confidence", 0.0) > 0.0 for s in spots),
          repr(spots[:1]))
    check("T5_dust_detect_src_outside_spot",
          all(math.hypot((s["src_x"] - s["x"]) * w, (s["src_y"] - s["y"]) * h) > 0.8 * s["radius"] * min(w, h)
              for s in spots), repr(spots[:1]))
    written = rep.get("grades", [])
    check("T5_dust_detect_wrote_grades_per_frame", len(written) == 8, f"wrote {len(written)}")
    valid_grades = 0
    for entry in written:
        p = Path(entry["btgrade"])
        doc = json.loads(p.read_text()) if p.exists() else {}
        ops = doc.get("ops", [])
        rt = [o for o in ops if o.get("op") == "retouch"]
        if doc.get("format") == "blazingtable-grade" and doc.get("version") == 1 and rt and \
                rt[0]["params"].get("spots"):
            valid_grades += 1
    check("T5_dust_detect_grades_are_valid_btgrade", valid_grades == len(written),
          f"{valid_grades}/{len(written)}")
    after = sorted(p.name for p in shoot_dir.iterdir())
    check("T5_dust_detect_never_touches_source_dir", before == after, f"{len(before)} -> {len(after)}")

    rc, so, se, _ = btio.run([CLI, "dust-detect", str(clean_dir), "--min-frames", "3",
                              "--sensitivity", "0.5", "--json"], timeout=900)
    rep_clean = json.loads(so) if rc == 0 else {}
    check("T5_dust_detect_clean_shoot_zero_false_positives",
          rc == 0 and rep_clean.get("ok") and rep_clean.get("spots") == [],
          f"rc={rc} spots={len(rep_clean.get('spots', []))}")

    frame0 = shoot_dir / "frame_00.dng"
    plain = td / "dust_plain.png"
    graded = td / "dust_graded.png"
    rc, log = render_ops(frame0, plain, [])
    check("T5_dust_frame_renders", rc == 0, log[-200:])
    grade0 = Path(written[0]["btgrade"]) if written else grades_dir / "frame_00.btgrade"
    rc, log = render_grade(frame0, grade0, graded)
    check("T5_dust_graded_render_ok", rc == 0, log[-200:])
    _, _, gp = luma_grid(plain)
    _, _, gg = luma_grid(graded)
    gw, gh = len(gp[0]), len(gp)

    def depth_delta(grid, px, py, R):
        acc_in, n_in, acc_out, n_out = 0.0, 0, 0.0, 0
        for y in range(max(0, int(py - 4 * R)), min(len(grid), int(py + 4 * R) + 1)):
            for x in range(max(0, int(px - 4 * R)), min(len(grid[0]), int(px + 4 * R) + 1)):
                d = math.hypot(x - px, y - py)
                if d <= 1.2 * R:
                    acc_in += grid[y][x]; n_in += 1
                elif 2.0 * R <= d <= 3.5 * R:
                    acc_out += grid[y][x]; n_out += 1
        ratio = (acc_in / max(n_in, 1)) / max(acc_out / max(n_out, 1), 1e-6)
        return abs(1.0 - ratio)

    worst_p, worst_g = 0.0, 0.0
    for (sx, sy) in DUST_SPOTS:
        px, py = sx * gw, sy * gh
        R = 0.008 * min(gw, gh)
        worst_p = max(worst_p, depth_delta(gp, px, py, R))
        worst_g = max(worst_g, depth_delta(gg, px, py, R))
    check("T5_dust_graded_render_removes_dust", worst_g < 0.45 * worst_p,
          f"plain |1-ratio|={worst_p:.4f} graded={worst_g:.4f}")

    store = td / "studio-store"
    paths = [str(shoot_dir / f"frame_{i:02d}.dng") for i in range(8)]
    req = {"jsonrpc": "2.0", "id": 7, "method": "dust.detect",
           "params": {"paths": paths, "sensitivity": 0.5, "min_frames": 3}}
    rc, so, se, _ = btio.run([CLI, "agent", "--store", str(store), "--rpc", json.dumps(req)], timeout=900)
    rpc = json.loads(so) if so.strip().startswith("{") else {}
    res = rpc.get("result", {}) if isinstance(rpc.get("result", {}), dict) else {}
    check("T5_dust_rpc_ok", rc == 0 and res.get("ok") is True, (se + so)[:300])
    rpc_spots = res.get("spots", [])
    check("T5_dust_rpc_returns_spots", len(rpc_spots) >= 3, f"n={len(rpc_spots)}")
    matched = 0
    for (sx, sy) in DUST_SPOTS:
        best = min(rpc_spots, key=lambda s: math.hypot((s["x"] - sx) * w, (s["y"] - sy) * h)) if rpc_spots else None
        if best and math.hypot((best["x"] - sx) * w, (best["y"] - sy) * h) <= 20.0:
            matched += 1
    check("T5_dust_rpc_recall_1.0", matched == len(DUST_SPOTS), f"matched {matched}/{len(DUST_SPOTS)}")
    check("T5_dust_rpc_matches_cli_spots",
          [(round(s["x"], 6), round(s["y"], 6)) for s in rpc_spots] ==
          [(round(s["x"], 6), round(s["y"], 6)) for s in spots],
          f"rpc={len(rpc_spots)} cli={len(spots)}")
    rc, so, se, _ = btio.run([CLI, "agent", "--store", str(store), "--describe"], timeout=300)
    check("T5_dust_rpc_advertised_in_describe", "dust.detect" in so, so[:200])


# ---------------------------------------------------------------------------
# 6. PatchMatch legality: the legal rectangle must never sample the spot disc
# ---------------------------------------------------------------------------
def _metal_clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _pm_legal_py(bx, by, cx, cy, radius_px, ph, wf, hf):
    """Mirror of retouch_pm_legal() in src/metal/retouch_fp32.metal."""
    if bx - ph < 0.0 or by - ph < 0.0 or bx + ph > wf - 1.0 or by + ph > hf - 1.0:
        return False
    min_px = math.floor(_metal_clamp(bx - ph, 0.0, wf - 1.0))
    max_px = min(math.floor(_metal_clamp(bx + ph, 0.0, wf - 1.0)) + 1.0, wf - 1.0)
    min_py = math.floor(_metal_clamp(by - ph, 0.0, hf - 1.0))
    max_py = min(math.floor(_metal_clamp(by + ph, 0.0, hf - 1.0)) + 1.0, hf - 1.0)
    nx = _metal_clamp(cx, min_px + 0.5, max(max_px, min_px) + 0.5)
    ny = _metal_clamp(cy, min_py + 0.5, max(max_py, min_py) + 0.5)
    dx, dy = nx - cx, ny - cy
    return dx * dx + dy * dy >= radius_px * radius_px


def _pm_sampled_pixels(bx, by, ph, wf, hf):
    """Every pixel index retouch_pm_cost() and retouch_sample() can read at (bx, by)."""
    pix = set()
    wmax, hmax = int(wf) - 1, int(hf) - 1
    for ty in range(-ph, ph + 1):
        for tx in range(-ph, ph + 1):
            px = int(math.floor(_metal_clamp(bx + tx, 0.0, wf - 1.0)))
            py = int(math.floor(_metal_clamp(by + ty, 0.0, hf - 1.0)))
            # cost() reads [px, py]; the bilinear retouch_sample() reads floor + 1 too.
            for qx in (px, min(px + 1, wmax)):
                for qy in (py, min(py + 1, hmax)):
                    pix.add((qx, qy))
    return pix


def test_pm_legal_boundary(td: Path) -> None:
    wf, hf, r = 64.0, 64.0, 5.0
    for ph, bx_step, bys in (
        (2, 1.0, (30.0, 32.0, 32.5, 33.9, 30.5, 31.0)),
        (0, 0.5, (20.0, 24.0, 25.0, 25.5, 26.0, 26.4, 27.0)),
    ):
        legal = 0
        bad = []
        for cx in (32.0, 32.2, 32.5, 32.8):
            for cy in (32.0, 32.5):
                n = int(round((45.0 - 20.0) / bx_step))
                for i in range(n):
                    bx = 20.0 + i * bx_step
                    for by in bys:
                        if not _pm_legal_py(bx, by, cx, cy, r, ph, wf, hf):
                            continue
                        legal += 1
                        for (px, py) in _pm_sampled_pixels(bx, by, ph, wf, hf):
                            d = math.hypot(px + 0.5 - cx, py + 0.5 - cy)
                            if d < r:
                                bad.append((cx, cy, bx, by, (px, py), round(d, 3)))
                                break
        check(f"T6_pm_legal_ph{ph}_has_legal_candidates", legal > 0, f"legal={legal}")
        check(f"T6_pm_legal_ph{ph}_zero_masked_samples", len(bad) == 0,
              f"{len(bad)} legal pairs sample inside disc, e.g. {bad[:3]}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bt_p18a_") as tds:
        td = Path(tds)
        test_heal_seamless(td)
        test_clone(td)
        test_remove(td)
        test_sensor_space_alignment(td)
        test_dust_radar(td)
        test_pm_legal_boundary(td)
    print(f"P18_TRACK_A_RESULT pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
