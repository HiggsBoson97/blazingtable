#!/usr/bin/env python3
"""Generic --edit-json <-> .btgrade contract regression.

Every operation and parameter comes from the compiler's own published contract
(`render --print-schema` -> `x-blazingtable-ops`) and from the public op
reference table (`skills/blazingtable/references/ops-and-grade.md`).
No operation has hand-written expectations: each one must
  * dump exactly the canonical keys it accepts,
  * show a pixel effect for every rendered key (or reject the key),
  * carry every `effect: "carried"` key verbatim through the canonical dump,
  * replay pixel-identically from the native `.btgrade` and from its canonical JSON,
  * reject unknown keys,
and the public reference must document exactly the accepted keys.
"""
import json, re, struct, subprocess, sys, tempfile, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / 'skills/blazingtable/references/ops-and-grade.md'
MASK_SOURCES = {'rasterfile'}


sys.path.insert(0, str(Path(__file__).resolve().parent))
import btio  # noqa: E402


def run(cmd, timeout=120):
    """Invoke the single `blazingtable` binary (subcommand inserted by btio)."""
    return btio.run_proc(cmd, timeout)


def png_signature(path):
    data = Path(path).read_bytes()
    pos, ihdr, idat = 8, b'', b''
    while pos < len(data):
        n = struct.unpack('>I', data[pos:pos + 4])[0]
        typ, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if typ == b'IHDR': ihdr = body
        if typ == b'IDAT': idat += body
    return ihdr + zlib.decompress(idat)


def f32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]


def same_value(v, g):
    if isinstance(v, (bool, str)) or v is None: return g == v
    if isinstance(v, dict): return isinstance(g, dict) and v.keys() == g.keys() and all(same_value(v[k], g[k]) for k in v)
    if isinstance(v, list): return isinstance(g, list) and len(g) == len(v) and all(map(same_value, v, g))
    return isinstance(g, (int, float)) and not isinstance(g, bool) and f32(g) == f32(v)


def write_cube(path, swap):
    lines = ['LUT_3D_SIZE 2']
    for b in (0, 1):
        for g in (0, 1):
            for r in (0, 1):
                rgb = (g, b, r) if swap else (r, g, b)
                lines.append(' '.join(f'{c:.1f}' for c in rgb))
    path.write_text('\n'.join(lines) + '\n')


def number_candidates(d):
    out = []
    for c in (d * 1.5 + 0.37, d * 0.5 - 0.29, d + 2.0, d - 2.0, 0.5, 0.1, d + 30.0, d - 45.0, d + 0.05):
        c = round(c, 4)
        if c != d and c not in out: out.append(c)
    return out


class Contract:
    def __init__(self, cli, tmp, check, schema_path=None):
        self.cli, self.tmp, self.check = cli, Path(tmp), check
        self.cache, self.n = {}, 0
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.image = self.tmp / 'contract.dng'
        gen = Path(cli).parent / 'gen_torture_dng'
        run([gen, self.image, 256, 176])
        self.cubes = [self.tmp / 'lut_a.cube', self.tmp / 'lut_b.cube']
        write_cube(self.cubes[0], False)
        write_cube(self.cubes[1], True)
        schema = json.loads(Path(schema_path).read_text() if schema_path else run([cli, '--print-schema']).stdout)
        self.ops = schema.get('x-blazingtable-ops', {})
        self.side_output = self.tmp / 'side-output.png'

    def string_candidates(self, key):
        fixtures = {
            'filepath': [str(c) for c in self.cubes],
            'mode': ['subject', 'background', 'point', 'box', 'text', 'sky'],
            'prompt': ['bright square', 'dark background'],
        }
        return fixtures.get(key, [])

    def render(self, ops, grade=None):
        key = json.dumps([ops, str(grade)], sort_keys=True)
        if key in self.cache and grade is None: return self.cache[key]
        self.n += 1
        out, spec = self.tmp / f'c{self.n}.png', self.tmp / f'c{self.n}.json'
        doc = {'ops': ops}
        spec.write_text(json.dumps(doc))
        self.side_output.unlink(missing_ok=True)
        extra = ['--write-grade', str(grade)] if grade else []
        r = run([self.cli, self.image, out, '--edit-json', spec, '--overwrite',
                 '--no-grade-autoload'] + extra)
        res = (r.returncode, self.signature(out) if r.returncode == 0 else None, r.stdout + r.stderr)
        self.cache[key] = res
        return res

    def replay(self, grade):
        self.n += 1
        out = self.tmp / f'c{self.n}.png'
        self.side_output.unlink(missing_ok=True)
        r = run([self.cli, self.image, grade, out, '--overwrite', '--no-grade-autoload'])
        return r.returncode, self.signature(out) if r.returncode == 0 else None

    def signature(self, out):
        side = png_signature(self.side_output) if self.side_output.exists() else b''
        return png_signature(out) + b'|' + side

    def dump(self, grade, op):
        d = run([self.cli, '--dump-grade-json', grade])
        if d.returncode != 0: return None
        return [o for o in json.loads(d.stdout).get('ops', []) if o['op'] == op]

    def base_params(self, spec):
        base = {k: self.string_candidates(k)[0] for k, p in spec['params'].items()
                if p['type'] == 'string' and not p.get('optional') and self.string_candidates(k)}
        base.update({k: str(self.side_output) for k, p in spec['params'].items() if p.get('effect') == 'writes_file'})
        return base

    def candidates(self, p, d):
        if 'enum' in p: return [v for v in p['enum'] if v != d]
        if p['type'] == 'boolean': return [not d]
        if p['type'] == 'string': return []
        if p['type'] == 'points': return [[{'x': 0.3, 'y': 0.4, 'label': 1}], [{'x': 0.7, 'y': 0.6, 'label': 1}]]
        if p['type'] == 'spots': return [[{'kind': 'remove', 'x': 0.5, 'y': 0.5, 'src_x': 0.4, 'src_y': 0.4, 'radius': 0.08, 'feather': 0.3, 'opacity': 1.0, 'space': 'upright'}], [{'kind': 'heal', 'x': 0.4, 'y': 0.4, 'src_x': 0.6, 'src_y': 0.6, 'radius': 0.06, 'feather': 0.3, 'opacity': 1.0, 'space': 'upright'}]]
        if p['type'] == 'integer': return [v for v in (d + 1, d - 1, d + 2, d + 4, 2, 1, 3) if v != d]
        if d is None and p.get('count'): return [[0.1 + 0.2 * i for i in range(p['count'])], [0.3 + 0.15 * i for i in range(p['count'])]]
        if isinstance(d, list): return [[c[i] for c in map(number_candidates, d)] for i in range(3)]
        return number_candidates(0.0 if d is None else d)

    def probe(self, op, key, value, alt, context):
        pa = {**context, key: value} if value is not None else {k: v for k, v in context.items() if k != key}
        pb = {**context, key: alt} if alt is not None else {k: v for k, v in context.items() if k != key}
        a = self.render([{'op': op, 'params': pa}])
        b = self.render([{'op': op, 'params': pb}])
        if a[0] != 0 or b[0] != 0: return None
        return a[1] != b[1]

    def check_carried(self, op, key, p, base, defaults):
        """A carried parameter must survive a `.btgrade` round trip verbatim.

        The schema marks it `effect: "carried"`: the validator accepts it, the GradeGraph
        stores it and the `.btgrade` writer re-emits it field-for-field, but no Metal uniform
        consumes it yet. Demanding a pixel delta from such a key would fail by design, so the
        contract it must satisfy is exact round-trip fidelity of a non-default value.
        """
        d = defaults.get(key, base.get(key))
        cands = self.string_candidates(key) if p['type'] == 'string' else self.candidates(p, d)
        cands = [c for c in cands if c != d]
        if not cands:
            self.check(f'C_{op}_{key}_carried_verbatim', True)
            return
        value = cands[0]
        grade = self.tmp / f'{op}-{key}-carried.btgrade'
        rc, _, out = self.render([{'op': op, 'params': {**base, key: value}}], grade)
        dumped = self.dump(grade, op) if rc == 0 else None
        got = (dumped[0].get('params', {}) if dumped else {}).get(key)
        self.check(f'C_{op}_{key}_carried_verbatim', rc == 0 and same_value(value, got),
                   f'rc={rc} got={got!r} want={value!r} {out[-120:]}')

    def check_op(self, op, spec):
        base = self.base_params(spec)
        grade = self.tmp / f'{op}-defaults.btgrade'
        rc, _, out = self.render([{'op': op, 'params': base}], grade)
        dumped = self.dump(grade, op) if rc == 0 else None
        self.check(f'C_{op}_accepts_defaults', rc == 0 and bool(dumped), out[-160:])
        if not dumped: return None
        defaults = dumped[0].get('params', {})
        canonical = {k for k, p in spec['params'].items() if 'alias_of' not in p}
        required = {k for k in canonical if not spec['params'][k].get('optional')}
        self.check(f'C_{op}_dump_keys_equal_contract', required <= set(defaults) <= canonical,
                   f'extra={sorted(set(defaults) - canonical)} missing={sorted(required - set(defaults))}')
        bad = self.render([{'op': op, 'params': {'definitely_not_a_parameter': 1}}])
        self.check(f'C_{op}_rejects_unknown_key', bad[0] != 0 and 'UNKNOWN_PARAM' in bad[2], f'rc={bad[0]}')

        def default_of(key, p):
            if 'alias_of' in p:
                m = re.match(r'(\w+)\[(\d+)\]', p['alias_of'])
                return defaults.get(m.group(1), [None] * 9)[int(m.group(2))] if m else defaults.get(p['alias_of'])
            if key in defaults or key in base: return defaults.get(key, base.get(key))
            if p.get('count'): return None
            return {'number': 0.0, 'integer': 0, 'boolean': False}.get(p['type'])

        active, pending = dict(base), []
        for key, p in spec['params'].items():
            if p.get('effect') == 'writes_file':
                rc, sig, out = self.render([{'op': op, 'params': base}])
                self.check(f'C_{op}_{key}_has_effect', rc == 0 and not sig.endswith(b'|'), out[-160:])
                continue
            if p.get('effect') == 'carried':
                self.check_carried(op, key, p, base, defaults)
                continue
            d = default_of(key, p)
            if 'enum' in p:
                bad_value = max(p['enum']) + 7
                r = self.render([{'op': op, 'params': {**base, key: bad_value}}])
                self.check(f'C_{op}_{key}_rejects_unsupported_value', r[0] != 0 and 'INVALID_PARAM_VALUE' in r[2], f'rc={r[0]}')
                if len(p['enum']) == 1: continue
            cands = self.string_candidates(key) if p['type'] == 'string' else self.candidates(p, d)
            found = next((c for c in cands[:10] if c != d and self.probe(op, key, d, c, base)), None)
            if found is None: pending.append((key, p, d, cands))
            elif 'alias_of' not in p: active[key] = found
        unresolved, progress = list(pending), True
        mode_contexts = []
        if 'mode' in spec['params'] and spec['params']['mode'].get('type') == 'string':
            mode_contexts = [{**base, 'mode': mv} for mv in self.string_candidates('mode') if mv != base.get('mode')]
        while unresolved and progress:
            progress = False
            for item in list(unresolved):
                key, p, d, cands = item
                others = {k: v for k, v in active.items() if k != key}
                contexts = [{**base, k: v} for k, v in others.items()] + [others] + mode_contexts
                found = next((c for ctx in contexts for c in cands[:10] if c != d and self.probe(op, key, d, c, ctx)), None)
                if found is None and d is None and len(cands) >= 2:
                    found = next((cands[0] for ctx in contexts if self.probe(op, key, cands[0], cands[1], ctx)), None)
                if found is None: continue
                unresolved.remove(item)
                progress = True
                self.check(f'C_{op}_{key}_has_effect', True)
                if 'alias_of' not in p: active[key] = found
        for key, p, d, cands in unresolved:
            self.check(f'C_{op}_{key}_has_effect', False,
                       'no pixel change for any probed value' if cands else 'no probe value available')
        for key, p in spec['params'].items():
            single = len(p.get('enum', [None, None])) == 1
            if (p.get('effect') != 'writes_file' and p.get('effect') != 'carried' and not single
                    and all(key != k for k, _, _, _ in pending)):
                self.check(f'C_{op}_{key}_has_effect', True)

        grade = self.tmp / f'{op}-active.btgrade'
        recipe = {'op': op, 'params': active}
        rc, direct, out = self.render([recipe], grade)
        rrc, replayed = self.replay(grade) if rc == 0 else (1, None)
        self.check(f'C_{op}_btgrade_replay_exact', rc == rrc == 0 and direct == replayed, out[-160:])
        dumped = self.dump(grade, op) or [{'params': {}}]
        got = dumped[0].get('params', {})
        lost = {k: (v, got.get(k)) for k, v in active.items() if not same_value(v, got.get(k))}
        if not spec.get('normalized'):
            self.check(f'C_{op}_dump_preserves_values', not lost, repr(lost)[:200])
        grade2 = self.tmp / f'{op}-canonical.btgrade'
        crc, recompiled, cout = self.render(dumped, grade2)
        self.check(f'C_{op}_canonical_json_recompile_exact', crc == 0 and recompiled == direct, cout[-160:])
        again = self.dump(grade2, op) if crc == 0 else None
        self.check(f'C_{op}_canonical_json_is_fixpoint', again == dumped, repr(again)[:200])
        return recipe

    def check_reference(self):
        text = REFERENCE.read_text()
        documented = {}
        # WHY: the reference carries non-op tables (error codes, XMP fields, P21 cull keys);
        # WHY: only rows under an `op` table header document engine ops.
        in_op_table = False
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith('|'):
                in_op_table = False
                continue
            cells = [c.strip() for c in stripped.strip('|').split('|')]
            if cells[0] in ('op', '`op`'):
                in_op_table = True
                continue
            if not in_op_table: continue
            if len(cells) < 2 or not cells[0].startswith('`'): continue
            ops = re.findall(r'`([a-z0-9_]+)`', cells[0])
            keys = set(re.findall(r'`([A-Za-z0-9_]+)`', cells[1]))
            for op in ops: documented[op] = keys
        for op, spec in self.ops.items():
            if op in MASK_SOURCES: continue
            accepted = set(spec['params'])
            canonical = {k for k, p in spec['params'].items() if 'alias_of' not in p}
            doc = documented.get(op, set())
            self.check(f'C_{op}_reference_documents_contract', op in documented and doc <= accepted and canonical <= doc,
                       f'doc_only={sorted(doc - accepted)} undocumented={sorted(canonical - doc)}')
        stray = sorted(set(documented) - set(self.ops))
        self.check('C_reference_lists_only_supported_ops', not stray, repr(stray))

    def run_all(self):
        self.check('C_contract_published', len(self.ops) > 0, f'ops={len(self.ops)}')
        recipes = []
        for op, spec in sorted(self.ops.items()):
            if op in MASK_SOURCES: continue
            r = self.check_op(op, spec)
            if r and op not in ('agx', 'sigmoid'): recipes.append(r)
        grade = self.tmp / 'all-ops.btgrade'
        rc, direct, out = self.render(recipes, grade)
        rrc, replayed = self.replay(grade) if rc == 0 else (1, None)
        d = run([self.cli, '--dump-grade-json', grade])
        crc, recompiled, _ = self.render(json.loads(d.stdout)['ops']) if d.returncode == 0 else (1, None, '')
        self.check('C_all_ops_btgrade_replay_exact', rc == rrc == 0 and direct == replayed, out[-160:])
        self.check('C_all_ops_canonical_json_recompile_exact', crc == 0 and recompiled == direct)
        self.check_patches_disable()
        self.check_reference()

    def check_patches_disable(self):
        # `patches` disable lowers every op through its own enabled flag: the op is
        # present when set and absent (disabled) after the patch. A silently ignored
        # patch leaves an enabled row.
        names = ['retouch', 'curves', 'colorslice', 'skinuniformity', 'halation']
        present = [op for op in names if op in self.ops]
        self.check('C_patches_disable_ops_present', len(present) == len(names), repr(present))
        ops = [{'op': op, 'params': {}} for op in present]
        base_grade = self.tmp / 'pd_base.btgrade'
        rc, _sig, out = self.render(ops, base_grade)
        db = run([self.cli, '--dump-grade-json', base_grade]) if rc == 0 else None
        base_ops = json.loads(db.stdout).get('ops', []) if db and db.returncode == 0 else None
        self.check('C_patches_baseline_renders', rc == 0 and base_ops is not None, out[-160:])
        if base_ops is None: return
        for op in present:
            rows = [o for o in base_ops if o['op'] == op]
            self.check(f'C_patches_baseline_{op}_enabled',
                       bool(rows) and all(o.get('enabled', True) for o in rows), repr(rows)[:200])
        self.n += 1
        out_png = self.tmp / f'pd{self.n}.png'
        spec = self.tmp / f'pd{self.n}.json'
        grade = self.tmp / f'pd{self.n}.btgrade'
        spec.write_text(json.dumps({'ops': ops,
                                    'patches': [{'action': 'disable', 'op': op} for op in present]}))
        r = run([self.cli, self.image, out_png, '--edit-json', spec, '--overwrite',
                 '--no-grade-autoload', '--write-grade', grade])
        self.check('C_patches_disable_renders', r.returncode == 0, (r.stdout + r.stderr)[-160:])
        if r.returncode != 0: return
        d = json.loads(run([self.cli, '--dump-grade-json', grade]).stdout or '{}')
        dumped = d.get('ops', [])
        for op in present:
            rows = [o for o in dumped if o['op'] == op]
            self.check(f'C_patches_disable_{op}_disabled',
                       all(not o.get('enabled', True) for o in rows), repr(rows)[:200])


def main():
    cli = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'build/blazingtable'
    schema_path = sys.argv[2] if len(sys.argv) > 2 else None
    fails = []

    def check(name, ok, detail=''):
        print(('PASS' if ok else 'FAIL'), name, detail if not ok else '', flush=True)
        if not ok: fails.append(name)

    with tempfile.TemporaryDirectory(prefix='bt_contract_') as td:
        Contract(cli, td, check, schema_path).run_all()
    print(f'CONTRACT_RESULT failures={len(fails)}')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
