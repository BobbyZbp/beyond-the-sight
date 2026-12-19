"""RV2R (scorer, not the builder): independent recomputation of the RV2 probe table from the calls files written by
code/rv2_read4.py, without its table code. Scoring C26a (i) re-implemented here: H3 = truly-moved objects called MOVED, or
GONE_ALTERED when the REAL frame's call is GONE_ALTERED too; F3 = truly-stayed objects not called STAYED; REAL row: H = moved
not STAYED, F = stayed not STAYED. Rule C40 (c)(1), v4 half only: |H3 - H3_real| <= .05 and |F3 - F3_real| <= .05 at a point.
Strength 0 = T3r4/T0_GT_p{k}.json (ground-truth scene-memory render), restricted to the same objects. Reads only; prints.
    PYTHONPATH= $B/env/rfr/bin/python code/rv2r_check.py
"""
import csv
import json

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
ROWS = ['RV2_s01', 'RV2_s02', 'RV2_s03', 'RV2_s05', 'RV2_s07']


def score(calls, key, is_real=False):
    hm = nm = fs = ns = gs = gm = 0
    for c in calls:
        cls = c[key]
        gone = cls == 'GONE_ALTERED'
        if c['truth'] == 1:
            nm += 1; gm += gone
            hm += (cls != 'STAYED') if is_real else (cls == 'MOVED' or (gone and c['REAL_v4'] == 'GONE_ALTERED'))
        else:
            ns += 1; gs += gone; fs += cls != 'STAYED'
    return dict(n_rec=len({c['recording'] for c in calls}), n_obj=len(calls), n_moved=nm, n_stayed=ns,
                H=hm / nm, F=fs / ns, g_st=gs / ns, g_mv=gm / nm)


def main():
    t0 = {k: json.load(open(OO + '/T3r4/T0_GT_p%d.json' % k)) for k in (0, 2)}
    probe, real_of = {}, {}
    with open(OO + '/tables/rv2_probe.csv') as f:
        lines = list(csv.DictReader(f))
    for i, r in enumerate(lines):
        if r['row'] != 'REAL':
            probe[(r['row'], r['point'])] = r; real_of[(r['row'], r['point'])] = lines[i + 1]
    import os
    verdict, mism, t0note = {}, [], []
    print('row,point,n_rec,n_obj,n_moved,n_stayed,H3,F3,H_real,F_real,dH,dF,gone_stayed,gone_moved,T0GT_H3,T0GT_F3,T0GT_gone_stayed,pass_v4')
    for row in ROWS:
        fn = OO + '/T3r4/%s_calls.json' % row.lower()
        if not os.path.exists(fn):
            print('MISSING calls file', fn); continue
        calls = json.load(open(fn))['calls']
        ok_all = True
        for k in (0, 2):
            cs = [c for c in calls if c['point'] == k]
            a = score(cs, row + '_v4'); r = score(cs, 'REAL_v4', True)
            # strength 0: same objects from the GT scene-memory row
            g = []
            for c in cs:
                key = '%s|%d' % (c['recording'], c['object'])
                if t0[k]['real'].get(key) != c['REAL_v4']:
                    t0note.append(('T0GT real differs', k, key, t0[k]['real'].get(key), c['REAL_v4']))
                if key not in t0[k]['per_sample']:
                    t0note.append(('T0GT pin absent', k, key)); continue
                g.append(dict(c, T0_v4=t0[k]['per_sample'][key][0]))
            z = score(g, 'T0_v4')
            dH, dF = a['H'] - r['H'], a['F'] - r['F']
            ok = round(abs(dH), 6) <= 0.05 and round(abs(dF), 6) <= 0.05
            ok_all &= ok
            print('%s,+%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%+.4f,%+.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s' % (
                row, k, a['n_rec'], a['n_obj'], a['n_moved'], a['n_stayed'], a['H'], a['F'], r['H'], r['F'], dH, dF,
                a['g_st'], a['g_mv'], z['H'], z['F'], z['g_st'], 'PASS' if ok else 'FAIL'))
            p = probe.get((row, '+%d' % k))
            if p is None:
                mism.append(('row missing in rv2_probe.csv', row, k)); continue
            pr = real_of[(row, '+%d' % k)]  # the REAL line that follows this row's line
            for nm, mine in (('H', r['H']), ('F', r['F'])):
                if pr['row'] != 'REAL' or abs(float(pr[nm]) - mine) > 6e-5:
                    mism.append((row, k, 'REAL_' + nm, pr[nm], mine))
            for nm, mine in (('n_rec', a['n_rec']), ('n_obj', a['n_obj']), ('n_moved', a['n_moved']), ('n_stayed', a['n_stayed']),
                             ('H', a['H']), ('F', a['F']), ('gone_share_stayed', a['g_st']), ('gone_share_moved', a['g_mv']),
                             ('dH_vs_real', dH), ('dF_vs_real', dF)):
                if abs(float(p[nm]) - mine) > (1.1e-4 if nm.startswith('d') else 6e-5):
                    mism.append((row, k, nm, p[nm], mine))
            want = 'within .05' if round(abs(dH), 6) <= 0.05 else 'outside .05'
            if p['band_H'] != want:
                mism.append((row, k, 'band_H', p['band_H'], want))
            want = 'within .05' if round(abs(dF), 6) <= 0.05 else 'outside .05'
            if p['band_F'] != want:
                mism.append((row, k, 'band_F', p['band_F'], want))
        verdict[row] = ok_all
    print('v4 half of rule (1), both points:', {r: ('PASS' if v else 'FAIL') for r, v in verdict.items()})
    passing = [r for r in ROWS if verdict.get(r)]
    print('largest passing strength:', passing[-1] if passing else 'none')
    print('differences vs rv2_probe.csv:', mism if mism else 'none')
    print('T0_GT notes (real call differs / pin absent):', len(t0note), t0note[:10])


if __name__ == '__main__':
    main()
