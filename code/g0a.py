"""G0a: reproduce the +8 survivor pin means from the official curve file. Writes tables/g0a.csv and logs/g0a.json."""
import json, math, sys, collections, hashlib, os
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
CC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/CURVE_CORRECTED/curve_corrected_p%d.json'
def pof(r, key='brier', out='outcome'):
    b = r[key]
    if b is None: return None
    return 1 - math.sqrt(b) if r[out] == 1 else math.sqrt(b)
res = {}
for pt in (0, 2, 8):
    d = json.load(open(CC % pt))
    pins = d['pins']
    by = collections.defaultdict(list)
    for r in pins: by[r['method']].append(r)
    seqs = sorted({r['scene'] for r in pins})
    h = hashlib.sha256('\n'.join(seqs).encode()).hexdigest()[:16]
    row = {'n_seq': len(seqs), 'seq_hash': h, 'methods': {k: len(v) for k, v in by.items()}}
    for split in ('undecided', 'visible', 'all'):
        sel = lambda r: split == 'all' or r['split'] == split
        F = [r for r in by['FROZEN'] if sel(r)]
        A = [r for r in by['A0'] if sel(r)]
        if not F:
            row[split] = {'n_pins': 0}; continue
        out = {'n_pins': len(F), 'real_moved': sum(r['outcome'] for r in F) / len(F), 'real_fell': sum(r['fell'] for r in F) / len(F)}
        for m in ('FROZEN', 'A0', 'STEPB2M', 'ORACLE', 'CLIMRANK', 'B2'):
            R = [r for r in by[m] if sel(r)]
            out[m + '_brier'] = sum(r['brier'] for r in R) / len(R)
            out[m + '_brier_fell'] = sum(r['brier_fell'] for r in R) / len(R)
            ps = [pof(r) for r in R]
            out[m + '_mean_p'] = sum(ps) / len(ps)
            out[m + '_share_p01'] = sum(1 for p in ps if p < 1e-9 or p > 1 - 1e-9) / len(ps)
        row[split] = out
    res['p%d' % pt] = row
json.dump(res, open(OO + '/logs/g0a.json', 'w'), indent=1)
u = res['p8']['undecided']
checks = [('real moved, +8 survivors', u['real_moved'], 0.031, 0.0005),
          ('A0 Brier moved, +8 survivors', u['A0_brier'], 0.110, 0.001),
          ('FROZEN Brier moved, +8 survivors', u['FROZEN_brier'], 0.031, 0.001),
          ('A0 share p in {0,1}, +8 survivors', u['A0_share_p01'], 0.697, 0.002)]
ok = True
with open(OO + '/tables/g0a.csv', 'w') as f:
    f.write('check,value,target,tolerance,pass,source\n')
    for name, v, t, tol in checks:
        p = abs(v - t) <= tol + 1e-12
        ok &= p
        f.write('%s,%.6f,%.3f,%.4f,%s,%s\n' % (name, v, t, tol, p, CC % 8))
        print('%-38s %.6f target %.3f +- %.4f  %s' % (name, v, t, tol, 'PASS' if p else 'FAIL'))
print('n pins +8 survivors', u['n_pins'], '| seq hash', res['p8']['seq_hash'], res['p0']['seq_hash'], res['p2']['seq_hash'], '| n seq', res['p8']['n_seq'])
for pt in (0, 2):
    print('p%d share01 survivors' % pt, {k: round(res['p%d' % pt][k].get('A0_share_p01', -1), 4) for k in ('undecided','visible','all')}, {k: res['p%d' % pt][k]['n_pins'] for k in ('undecided','visible','all')})
print('G0a', 'PASS' if ok else 'FAIL')
