"""T2c (overfit/STEP1_DESIGN.md, written before this ran): do the small cross-fitted fits do better on recordings they were fitted
on than on recordings they were not? CPU only; reads TRAIN dev only; changes nothing in the frozen rows.
Paired per recording r (fold j): OUT = the frozen cross-fit (fit/choice made without fold j, as in the paper); IN = mean over the 4
fits/choices that included fold j. Same pins, same recording, only "was r in the fit" differs. Statistic: mean over recordings of
[OUT - IN] per-recording moved Brier (all scored pins), paired bootstrap (harness.boot, 10,000, default_rng(0)).
OVERFIT if OUT - IN > +0.01 with the 95 % CI entirely above 0 (per row and point; reported for +0, +2, +8).
Rows: T-PLATT (Platt on A0, egb.crossfit's Platt: [1, logit q], all pins, L2 1e-3), L-PLATT (same on STEPB2M; possibly in-sample),
TSEL and STACK (their per-fold choices from T2/tsel|stack/select_p*.json, rebuilt with their own code; members scored with their
weights, no resampling, for both IN and OUT, so the OUT value differs slightly from the resampled row in the paper).
    PYTHONPATH=.../rfr-v2-stage0 python ovf_t2c.py [--rows platt,tsel,stack]  ->  overfit/results/T2c.json, tables/ovf_t2c.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E  # noqa: E402
import cmr as C  # noqa: E402
import tsel as T  # noqa: E402
import stack as S  # noqa: E402
from v3 import harness as H  # noqa: E402

OO = E.OO
POINTS = (0, 2, 8)


def platt(teacher, k):
    F = json.load(open(OO + '/T2/egb/features_%s_p%d.json' % (teacher, k)))
    rows = F['rows']
    folds = sorted({r['fold'] for r in rows})
    W = {}
    for fo in folds:
        tr = [r for r in rows if r['fold'] != fo]
        W[fo] = E.fit_logit(E.design(tr, 'q')[:, :2], np.array([r['y'] for r in tr], float))
    X = E.design(rows, 'q')[:, :2]
    P = {fo: 1 / (1 + np.exp(-(X @ W[fo]))) for fo in folds}
    out, inn = {}, {}
    for i, r in enumerate(rows):
        o = (P[r['fold']][i] - r['y']) ** 2
        n = np.mean([(P[fo][i] - r['y']) ** 2 for fo in folds if fo != r['fold']])
        out.setdefault(r['scene'], []).append(o); inn.setdefault(r['scene'], []).append(n)
    chk = max(abs(P[r['fold']][i] - r['p_platt']) for i, r in enumerate(rows))       # must reproduce the frozen cross-fit
    return {s: float(np.mean(v)) for s, v in out.items()}, {s: float(np.mean(v)) for s, v in inn.items()}, float(chk)


def selector(name, k, floor):
    sel = json.load(open(OO + '/T2/%s/select_p%d.json' % (name, k)))
    F = json.load(open(OO + '/T2/egb/features_A0_p%d.json' % k))
    rows = F['rows']; its = E.items_for(k)
    fold = {r['scene']: r['fold'] for r in rows}
    out, inn = {}, {}
    for s in sorted(fold):
        rs = [r for r in rows if r['scene'] == s]
        truth = dict(np.load(its[s]['sealed']))
        cache, score = {}, {}
        for fo in range(5):
            if name == 'tsel':
                M, oi = sel['choice'][str(fo)]
                key = (M, oi)
                if key not in score:
                    if M not in cache:
                        it = dict(its[s]); it[M] = T.teacher_path(its[s], M, k)
                        cache[M] = C.prep_item(it, rs, M)
                    d = cache[M]
                    kind, eps, rho = T.OPTIONS[oi]
                    w = np.concatenate([d['w'], [0.0]]) if kind == 'identity' else C.weights_for(d, eps, rho)[0]
                    score[key] = d, w
            else:
                ch = sel['choice'][str(fo)]
                alpha = tuple(ch['alpha'][m] for m in sel['candidates']); oi = [list(x) for x in S.OPTIONS].index(list(ch['option']))
                key = (alpha, oi)
                if key not in score:
                    if 'ds' not in cache:
                        ds = []
                        for M in sel['candidates']:
                            it = dict(its[s]); it[M] = T.teacher_path(its[s], M, k)
                            ds.append(C.prep_item(it, rs, M))
                        cache['ds'] = ds
                    d = S.pool(cache['ds'], alpha); score[key] = d, S.weights(d, oi)
        br = {}
        for key, (d, w) in score.items():
            res = [r for r in H.score_item(dict(position=d['P'], quaternion=d['Q'], weight=w), truth, floor) if r['role'] == 2]
            br[key] = float(np.mean([r['brier'] for r in res]))

        def key_of(fo):
            if name == 'tsel':
                return tuple(sel['choice'][str(fo)])
            ch = sel['choice'][str(fo)]
            return (tuple(ch['alpha'][m] for m in sel['candidates']), [list(x) for x in S.OPTIONS].index(list(ch['option'])))
        out[s] = br[key_of(fold[s])]
        inn[s] = float(np.mean([br[key_of(fo)] for fo in range(5) if fo != fold[s]]))
    return out, inn, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', default='platt,tsel,stack'); a = ap.parse_args()
    t0 = time.time(); floor = H.d_floor()
    res, csv = {}, ['row,point,n_rec,mean_out,mean_in,out_minus_in,lo,hi,overfit']
    for k in POINTS:
        todo = []
        if 'platt' in a.rows:
            todo += [('T-PLATT', lambda: platt('A0', k)), ('L-PLATT', lambda: platt('STEPB2M', k))]
        if 'tsel' in a.rows:
            todo.append(('TSEL', lambda: selector('tsel', k, floor)))
        if 'stack' in a.rows:
            todo.append(('STACK', lambda: selector('stack', k, floor)))
        for name, fn in todo:
            o, i, chk = fn()
            Sx = sorted(o); d = np.array([o[s] - i[s] for s in Sx]); bs = H.boot(d)
            lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            ov = d.mean() > 0.01 and lo > 0
            res['%s|+%d' % (name, k)] = dict(n=len(Sx), out=float(np.mean([o[s] for s in Sx])), inn=float(np.mean([i[s] for s in Sx])),
                                             diff=float(d.mean()), lo=lo, hi=hi, overfit=bool(ov), reproduces_frozen_max_abs=chk,
                                             identical_choice_share=float(np.mean(d == 0)))
            csv.append('%s,%d,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,%s' % (name, k, len(Sx), res['%s|+%d' % (name, k)]['out'], res['%s|+%d' % (name, k)]['inn'], d.mean(), lo, hi, ov))
            print(csv[-1], '| %.0fs' % (time.time() - t0), flush=True)
    os.makedirs(OO + '/overfit/results', exist_ok=True)
    prev = json.load(open(OO + '/overfit/results/T2c.json')) if os.path.exists(OO + '/overfit/results/T2c.json') else {}
    prev.update(res); prev['rule'] = 'overfit/STEP1_DESIGN.md T2c'
    json.dump(prev, open(OO + '/overfit/results/T2c.json', 'w'), indent=1)
    rows = ['row,point,n_rec,mean_out,mean_in,out_minus_in,lo,hi,overfit'] + sorted(
        '%s,%s,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,%s' % (kk.split('|')[0], kk.split('|')[1][1:], v['n'], v['out'], v['inn'], v['diff'], v['lo'], v['hi'], v['overfit'])
        for kk, v in prev.items() if isinstance(v, dict))
    open(OO + '/tables/ovf_t2c.csv', 'w').write('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
