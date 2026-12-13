#!/usr/bin/env python3
"""Targeted regression tests for p1b-rendering-parity (#5, #6, #7, #9)."""
import json, os, re, struct, subprocess, sys, tempfile, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / 'build'
CLI = B / "blazingtable"
GEN = B / 'gen_torture_dng'
PARITY = B / 'parity_check'
fail = []

sys.path.insert(0, str(Path(__file__).resolve().parent))
import btio  # noqa: E402


def run(cmd, timeout=90):
    """Run a command; `blazingtable` calls get the subcommand inserted by btio."""
    return subprocess.run(btio.cli_argv(cmd), capture_output=True, text=True, timeout=timeout)


def check(name, ok, detail=''):
    print(('PASS' if ok else 'FAIL'), name, detail)
    if not ok:
        fail.append((name, detail))


def sips_dims(path):
    r = run(['sips', '-g', 'pixelWidth', '-g', 'pixelHeight', path], timeout=30)
    w = re.search(r'pixelWidth:\s*(\d+)', r.stdout)
    h = re.search(r'pixelHeight:\s*(\d+)', r.stdout)
    return (int(w.group(1)), int(h.group(1))) if (w and h) else (0, 0)


def read_png_rgb(path):
    b = path.read_bytes()
    pos = 8
    dat = b''
    while pos < len(b):
        n = struct.unpack('>I', b[pos:pos + 4])[0]
        typ = b[pos + 4:pos + 8]
        d = b[pos + 8:pos + 8 + n]
        pos += 12 + n
        if typ == b'IHDR':
            w, h, bd, ct, _, _, _ = struct.unpack('>IIBBBBB', d)
        elif typ == b'IDAT':
            dat += d
    raw = zlib.decompress(dat)
    ch = 4 if ct == 6 else 3
    bpp = 2 if bd == 16 else 1
    stride = w * ch * bpp
    rows = []
    prev = bytearray(stride)
    off = 0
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
                cur[i] = (cur[i] + ((a + up) >> 1)) & 255
            elif filt == 4:
                p = a + up - ul
                pa, pb, pc = abs(p - a), abs(p - up), abs(p - ul)
                pr = a if pa <= pb and pa <= pc else (up if pb <= pc else ul)
                cur[i] = (cur[i] + pr) & 255
        rows.append(bytes(cur))
        prev = cur
    return w, h, bd, ch, bpp, rows


def pixel_f32(rows, bd, ch, bpp, x, y):
    i = x * ch * bpp
    if bd == 16:
        scale = 1.0 / 65535.0
        return tuple(struct.unpack('>H', rows[y][i + c * 2:i + c * 2 + 2])[0] * scale for c in range(3))
    scale = 1.0 / 255.0
    return tuple(rows[y][i + c] * scale for c in range(3))


def srgb_to_linear(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def parse_parity(p1, p2):
    r = run([PARITY, p1, p2], timeout=60)
    out = r.stdout + '\n' + r.stderr
    m_de = re.search(r'(?:mean[_\s]?de2000|dE2000)[^0-9]*([0-9.]+)', out, re.I)
    m_psnr = re.search(r'PSNR[^0-9]*([0-9.]+|inf)', out, re.I)
    de = float(m_de.group(1)) if m_de else 999.0
    psnr = float('inf') if (m_psnr and m_psnr.group(1).lower() == 'inf') else (float(m_psnr.group(1)) if m_psnr else 0.0)
    return r.returncode == 0, de, psnr, out.strip()


def main():
    if not CLI.exists() or not GEN.exists():
        print('missing build products')
        return 2

    with tempfile.TemporaryDirectory(prefix='bt_p1b_reg_') as td:
        t = Path(td)

        def cli(inp, out, *args, timeout=90):
            return run([CLI, inp, out, *args, '--overwrite', '--log-json'], timeout)

        # ------------------------------------------------------------------
        # Fix #5: Fujifilm X-Trans single EXIF orientation + GPU-only path
        # ------------------------------------------------------------------
        raw_loader_src = (ROOT / 'src/core/raw_loader.mm').read_text()
        has_cpu_demosaic = ('dcraw_process' in raw_loader_src) or ('dcraw_make_mem_image' in raw_loader_src)
        check('P1B_5a_xtrans_no_cpu_demosaic_fallback', not has_cpu_demosaic,
              'found dcraw_process/dcraw_make_mem_image in raw_loader.mm' if has_cpu_demosaic else 'clean')

        xt1 = t / 'xt1.dng'
        xt6 = t / 'xt6.dng'
        gxt = run([GEN, xt1, 780, 540, 'xtrans'], timeout=30)
        data = bytearray(xt1.read_bytes())
        needle = struct.pack('<HHII', 274, 3, 1, 1)
        idx = data.find(needle)
        if idx >= 0:
            data[idx:idx + 12] = struct.pack('<HHII', 274, 3, 1, 6)
        xt6.write_bytes(data)

        r_xt1 = cli(xt1, t / 'xt1.png')
        r_xt6 = cli(xt6, t / 'xt6.png')
        j_xt1 = json.loads(r_xt1.stdout) if r_xt1.returncode == 0 else {}
        j_xt6 = json.loads(r_xt6.stdout) if r_xt6.returncode == 0 else {}
        dims_xt1 = sips_dims(t / 'xt1.png') if (t / 'xt1.png').exists() else (0, 0)
        dims_xt6 = sips_dims(t / 'xt6.png') if (t / 'xt6.png').exists() else (0, 0)
        check('P1B_5b_xtrans_orient6_single_rotation',
              gxt.returncode == 0 and idx >= 0 and r_xt1.returncode == 0 and r_xt6.returncode == 0
              and j_xt1.get('geometry', {}).get('out_width') == 780
              and j_xt1.get('geometry', {}).get('out_height') == 540
              and j_xt6.get('geometry', {}).get('out_width') == 540
              and j_xt6.get('geometry', {}).get('out_height') == 780
              and dims_xt1 == (780, 540) and dims_xt6 == (540, 780)
              and j_xt1.get('audit', {}).get('nan_count') == 0
              and j_xt6.get('audit', {}).get('nan_count') == 0,
              f'dims1={dims_xt1} dims6={dims_xt6}')

        # ------------------------------------------------------------------
        # Fix #6: Daemon vs cold CLI parity (upscale geometry + 16-bit HDR-PQ HEIC)
        # ------------------------------------------------------------------
        dng = t / 'base.dng'
        gb = run([GEN, dng, 640, 480], timeout=30)
        check('P1B_setup_base_dng', gb.returncode == 0)

        sess = f'p1b_reg_{os.getpid()}'
        try:
            # 6a. Upscale 640x480 -> 1280x960
            up_cold = t / 'up_cold.png'
            up_warm = t / 'up_warm.png'
            rc_up_c = cli(dng, up_cold, '--width', 1280, '--height', 960, '--upscale', '1')
            rc_up_w = cli(dng, up_warm, '--session', sess, '--width', 1280, '--height', 960, '--upscale', '1')
            d_up_c = sips_dims(up_cold) if up_cold.exists() else (0, 0)
            d_up_w = sips_dims(up_warm) if up_warm.exists() else (0, 0)
            same_up_bytes = up_cold.exists() and up_warm.exists() and up_cold.read_bytes() == up_warm.read_bytes()
            check('P1B_6a_daemon_upscale_parity',
                  rc_up_c.returncode == 0 and rc_up_w.returncode == 0
                  and d_up_c == (1280, 960) and d_up_w == (1280, 960) and same_up_bytes,
                  f'cold={d_up_c} warm={d_up_w} exact={same_up_bytes}')

            # 6b. 16-bit HDR-PQ HEIC parity (cold CLI vs warm daemon)
            pq_cold = t / 'pq_cold.heic'
            pq_warm = t / 'pq_warm.heic'
            rc_pq_c = cli(dng, pq_cold, '--hdr-pq')
            rc_pq_w = cli(dng, pq_warm, '--session', sess, '--hdr-pq')
            pq_c_png = t / 'pq_cold_dec.png'
            pq_w_png = t / 'pq_warm_dec.png'
            s1 = run(['sips', '-s', 'format', 'png', pq_cold, '--out', pq_c_png], timeout=30) if pq_cold.exists() else None
            s2 = run(['sips', '-s', 'format', 'png', pq_warm, '--out', pq_w_png], timeout=30) if pq_warm.exists() else None
            pq_ok = False
            pq_detail = ''
            if rc_pq_c.returncode == 0 and rc_pq_w.returncode == 0 and s1 and s1.returncode == 0 and s2 and s2.returncode == 0:
                if PARITY.exists():
                    ok_p, de, psnr, raw_out = parse_parity(pq_c_png, pq_w_png)
                    pq_ok = ok_p and de <= 0.1 and psnr >= 60.0
                    pq_detail = f'dE2000={de:.6f} PSNR={psnr:.2f}'
                else:
                    pq_ok = pq_c_png.read_bytes() == pq_w_png.read_bytes()
                    pq_detail = f'exact={pq_ok}'
            else:
                pq_detail = f'rc_c={rc_pq_c.returncode} rc_w={rc_pq_w.returncode}'
            check('P1B_6b_daemon_hdr_pq_16bit_parity', pq_ok, pq_detail)
        finally:
            run([CLI, '--daemon-stop', '--session', sess], timeout=20)

        # ------------------------------------------------------------------
        # Fix #7: --no-fusion genuinely disables fusion (fused_ops=0) + pixel parity
        # ------------------------------------------------------------------
        edit_f = t / 'fusion_edit.json'
        edit_f.write_text(json.dumps({
            'ops': [
                {'op': 'exposure', 'params': {'exposure': 0.5}},
                {'op': 'colorbalancergb', 'params': {'chroma_global': 0.15, 'vibrance': 0.1}},
                {'op': 'colorequal', 'params': {'sat': [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'hue': [0.0]*8, 'bright': [0.0]*8, 'threshold': 0.0}},
                {'op': 'agx', 'params': {'curve_contrast_around_pivot': 2.8}},
            ]
        }))
        out_fused = t / 'fused.png'
        out_unfused = t / 'unfused.png'
        r_f = cli(dng, out_fused, '--edit-json', edit_f)
        r_u = cli(dng, out_unfused, '--edit-json', edit_f, '--no-fusion')
        j_f = json.loads(r_f.stdout) if r_f.returncode == 0 else {}
        j_u = json.loads(r_u.stdout) if r_u.returncode == 0 else {}

        def get_fused_ops(j):
            if 'fused_ops' in j:
                return j['fused_ops']
            for v in j.values():
                if isinstance(v, dict) and 'fused_ops' in v:
                    return v['fused_ops']
            return -1

        f_ops = get_fused_ops(j_f)
        u_ops = get_fused_ops(j_u)
        if PARITY.exists() and out_fused.exists() and out_unfused.exists():
            ok_p, de, psnr, _ = parse_parity(out_fused, out_unfused)
            nf_parity = ok_p and de <= 0.1 and psnr >= 60.0
            nf_detail = f'fused_ops={f_ops} unfused_ops={u_ops} dE2000={de:.6f} PSNR={psnr:.2f}'
        else:
            nf_parity = out_fused.exists() and out_unfused.exists()
            nf_detail = f'fused_ops={f_ops} unfused_ops={u_ops} rc_f={r_f.returncode} rc_u={r_u.returncode} err={r_f.stderr[-120:]}'
        check('P1B_7_no_fusion_flag_and_parity',
              r_f.returncode == 0 and r_u.returncode == 0 and f_ops > 0 and u_ops == 0 and nf_parity,
              nf_detail)

        # ------------------------------------------------------------------
        # Fix #9: Single-applied mask opacity in toneequal (50% masked == 50% uniform)
        # ------------------------------------------------------------------
        def te_spec(opacity_pct, masked):
            mask = {'opacity': opacity_pct}
            if masked:
                mask['shapes'] = [{'type': 'circle', 'cx': 0.5, 'cy': 0.5, 'radius': 0.45, 'feather': 0.0}]
            return {'ops': [{'op': 'toneequal', 'params': {'ev': [1.2] * 9, 'smoothing': 1.0}, 'mask': mask}]}

        (t / 'te_base.json').write_text(json.dumps({'ops': []}))
        (t / 'te_u50.json').write_text(json.dumps(te_spec(50.0, False)))
        (t / 'te_m50.json').write_text(json.dumps(te_spec(50.0, True)))
        (t / 'te_u25.json').write_text(json.dumps(te_spec(25.0, False)))

        for name in ('base', 'u50', 'm50', 'u25'):
            r = cli(dng, t / f'te_{name}.png', '--edit-json', t / f'te_{name}.json', '--bpp', '16')
            if r.returncode != 0:
                check(f'P1B_9_render_{name}', False, r.stderr[-160:])

        def center_lin_luma(p):
            w, h, bd, ch, bpp, rows = read_png_rgb(p)
            rgb = pixel_f32(rows, bd, ch, bpp, w // 2, h // 2)
            lin = tuple(srgb_to_linear(c) for c in rgb)
            return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

        l_base = center_lin_luma(t / 'te_base.png')
        l_u50 = center_lin_luma(t / 'te_u50.png')
        l_m50 = center_lin_luma(t / 'te_m50.png')
        l_u25 = center_lin_luma(t / 'te_u25.png')
        diff_50 = abs(l_m50 - l_u50)
        diff_25 = abs(l_m50 - l_u25)
        ratio = (l_m50 - l_base) / max(l_u50 - l_base, 1e-9)
        check('P1B_9_toneequal_single_mask_opacity',
              diff_50 < 1e-4 and diff_25 > 0.005 and abs(ratio - 1.0) < 0.01 and l_u50 > l_base,
              f'base={l_base:.4f} u25={l_u25:.4f} u50={l_u50:.4f} m50={l_m50:.4f} ratio={ratio:.4f} |m50-u50|={diff_50:.6f} |m50-u25|={diff_25:.6f}')

    print(f'\nP1B_RESULT failures={len(fail)}')
    return 1 if fail else 0


if __name__ == '__main__':
    sys.exit(main())
