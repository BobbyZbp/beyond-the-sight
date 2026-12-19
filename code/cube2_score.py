"""CUBE PORT 2 state-level table, S1-S3 (decision.md C64 (5)), ONCE, on the development recordings, POST-ACCEPTANCE ONLY
(refuses without cube/port2/ACCEPTED; refuses to overwrite its output). Truth = cube/pins_p<k>.json (cube_rows.py: harness rule,
t_turn -> t_return, > 2 cm or tilt > 45 deg; scored cubes = role 2 with valid t_turn and t_return poses).

    python cube2_score.py --points 2,8        -> tables/cube2_state_rows.csv + cube/port2/score.json

Rows: CUBE-METHOD (transfer gate, SYS-M future 1 / futures 1-4), CUBE-METHOD-XFIT (cube-fold gate), NAIVE (A0 weighted systematic
draw, sample 0 / samples 0-3), SYSMW (top-4 physics without the gate), RULEGATE_A0, FROZEN (last look pose), CLIM (pins p_clim).
S1 d' of the first future on cubes NOT seen moving ("undecided"); S2 coverage@4 (one of the first 4 futures' moved vector equals the
truth on EVERY scored cube of the recording) minus FROZEN, paired; S3 false-alarm rate on truly-stayed cubes, row minus NAIVE,
paired. d' with the +.5 correction (results_r123.agg). Bootstrap over recordings, 10,000 resamples, numpy default_rng(0).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cube2_lib as C  # noqa: E402

NB = 10000
ROWS_K = {'CUBE-METHOD': ('TRANSFER', 'SYS-M'), 'CUBE-METHOD-XFIT': ('XFIT', 'SYS-M'), 'NAIVE': ('TRANSFER', 'NAIVE'),
          'SYSMW': ('TRANSFER', 'SYSMW'), 'RULEGATE_A0': ('TRANSFER', 'RULEGATE_A0')}


def dprime(S):
    from scipy.stats import norm
    return norm.ppf((S[..., 0] + .5) / (S[..., 1] + 1)) - norm.ppf((S[..., 2] + .5) / (S[..., 3] + 1))


def ci(v):
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def run(k, out_rows, res):
    pins = json.load(open(C.CU + '/pins_p%d.json' % k))
    truth, split, pf, pc = {}, {}, {}, {}
    for r in pins:
        key = (r['scene'], int(r['object']))
        truth[key] = bool(r['outcome']); split[key] = r['split']; pf[key] = r['p_frozen'] >= .5; pc[key] = r['p_clim'] >= .5
    fut = {g: json.load(open('%s/belief/%s/futures_p%d.json' % (C.P2, g, k)))['recordings'] for g in ('TRANSFER', 'XFIT')
           if os.path.exists('%s/belief/%s/futures_p%d.json' % (C.P2, g, k))}
    recs = sorted({s for s, _ in truth})
    usable = C.recordings(k)
    assert set(recs) == set(usable), 'pins and usable recordings differ'
    # per-recording vectors: row -> scene -> (objs, futures (S, n) bool)
    V = {}
    for row, (g, key) in ROWS_K.items():
        if g not in fut:
            continue
        D = {}
        for s in recs:
            f = fut[g].get(s)
            if f is None:
                continue
            objs = [o for o in f['objects'] if (s, o) in truth]
            col = [f['objects'].index(o) for o in objs]
            F4 = np.array(f['futures']['%s|4' % key], bool)[:, col]
            D[s] = (objs, F4)
        V[row] = D
    for row, pk in (('FROZEN', pf), ('CLIM', pc)):
        V[row] = {s: ([o for (ss, o) in truth if ss == s], np.array([[pk[(s, o)] for (ss, o) in truth if ss == s]], bool)) for s in recs}
    run_recs = sorted(set.intersection(*[set(V[r]) for r in V]))
    idx = np.random.default_rng(0).integers(0, len(run_recs), size=(NB, len(run_recs)))
    out = {'n_usable': len(recs), 'n_run': len(run_recs)}
    X1, Xf, Cov = {}, {}, {}
    for row, D in V.items():
        a = np.zeros((len(run_recs), 4)); b = np.zeros((len(run_recs), 4)); cv = np.zeros(len(run_recs))
        for i, s in enumerate(run_recs):
            objs, F4 = D[s]
            y = np.array([truth[(s, o)] for o in objs]); und = np.array([split[(s, o)] == 'undecided' for o in objs])
            f1 = F4[0]
            a[i] = [(f1 & y & und).sum(), (y & und).sum(), (f1 & ~y & und).sum(), (~y & und).sum()]   # S1 on undecided
            b[i] = [(f1 & y).sum(), y.sum(), (f1 & ~y).sum(), (~y).sum()]                           # all cubes
            cv[i] = float(any((F4[j] == y).all() for j in range(min(4, len(F4)))))
        X1[row], Xf[row], Cov[row] = a, b, cv
        S = a[idx].sum(1); Sb = b[idx].sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[row] = dict(S1_dprime_undecided=float(dprime(a.sum(0))), S1_ci=ci(dprime(S)), H_und=float(a[:, 0].sum() / max(a[:, 1].sum(), 1)),
                            F_und=float(a[:, 2].sum() / max(a[:, 3].sum(), 1)), n_und_moved=int(a[:, 1].sum()), n_und_stayed=int(a[:, 3].sum()),
                            dprime_all=float(dprime(b.sum(0))), F_all=float(b[:, 2].sum() / max(b[:, 3].sum(), 1)),
                            F_all_ci=ci(Sb[:, 2] / Sb[:, 3]), cov4=float(cv.mean()), cov4_ci=ci(cv[idx].mean(1)))
    for row in V:
        with np.errstate(invalid='ignore', divide='ignore'):
            d2 = Cov[row][idx].mean(1) - Cov['FROZEN'][idx].mean(1)
            Sa, Sn = Xf[row][idx].sum(1), Xf['NAIVE'][idx].sum(1)
            d3 = Sa[:, 2] / Sa[:, 3] - Sn[:, 2] / Sn[:, 3]
        out[row]['S2_cov4_minus_frozen'] = float(Cov[row].mean() - Cov['FROZEN'].mean()); out[row]['S2_ci'] = ci(d2)
        out[row]['S3_F_minus_naive'] = float(Xf[row][:, 2].sum() / Xf[row][:, 3].sum() - Xf['NAIVE'][:, 2].sum() / Xf['NAIVE'][:, 3].sum())
        out[row]['S3_ci'] = ci(d3)
        o = out[row]
        out_rows.append('%d,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
            k, row, len(recs), len(run_recs), o['n_und_moved'], o['n_und_stayed'], o['S1_dprime_undecided'], *o['S1_ci'], o['H_und'], o['F_und'],
            o['cov4'], *o['cov4_ci'], o['S2_cov4_minus_frozen'], *o['S2_ci'], o['F_all'], o['S3_F_minus_naive'], *o['S3_ci']))
    res[str(k)] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', default='2,8')
    a = ap.parse_args()
    assert os.path.exists(C.P2 + '/ACCEPTED'), 'scoring only after the commander accepts (cube/port2/ACCEPTED)'
    dst = C.OO + '/tables/cube2_state_rows.csv'
    if os.path.exists(dst) or os.path.exists(C.P2 + '/score.json'):
        raise SystemExit('score exists: C64 (3) scores once')
    lines = ['point,row,n_usable,n_run,n_und_moved,n_und_stayed,S1_dprime_und,S1_lo,S1_hi,H_und,F_und,cov4,cov4_lo,cov4_hi,'
             'S2_minus_frozen,S2_lo,S2_hi,F_all,S3_minus_naive,S3_lo,S3_hi']
    res = {}
    for k in [int(x) for x in a.points.split(',')]:
        run(k, lines, res)
    C.jdump(res, C.P2 + '/score.json')
    open(dst, 'x').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
