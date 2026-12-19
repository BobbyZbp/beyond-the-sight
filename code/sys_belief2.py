"""SYS2 belief design v2 (decision.md C6, task card A2 from the coordinator; written 2026-12-11 PST before any SYS2 number existed).
CPU only, single process; reads TRAIN dev only. Imports sys_belief / egb / cmr; edits nothing existing.
Rule (C6, not deviated from):
  g_i  = cross-fitted A0FIX evidence gate (sys/features_A0FIX_p{k}.json written by sys_belief.py: 'rows' p_star = fit on the
         other 4 folds; 'nested'[j] = p_star of other-fold recordings from fits that also exclude fold j).
  d_i  = 1 if seen moving during the look (FROZEN split == 'visible'; equals egb s == 'mover'), else 1[g_i >= tau].
  tau  per point and held-out fold j, chosen on the other 4 folds with the nested gate values of fold j (no outcome of fold j
       anywhere), grid 0.05..0.95 step 0.05, state-level H and F of d over all scored pins of those folds (pooled):
       "SYS"   = max (H - F);  "SYS-C" = max H subject to F <= 0.05 (none feasible -> the largest tau). Ties -> larger tau.
       Every (fold, point, tau, H, F) is logged to logs/method_variants.jsonl (method "SYS2").
  K4   whole A0FIX members only: mismatch_m = #scored pins whose moved indicator in member m (harness.outcome vs the turn pose,
       the scorer's rule) differs from d; systematic draw (sys_belief.sys4, seed 0) by A0FIX weight among the members at the
       minimum mismatch (repeats allowed).  NOGATE = sys4 on plain A0FIX weights.  NAIVE = existing sys/naive (A0 weights).
    python sys_belief2.py --point 0|2|8 [--quick]   ->  sys/belief2/{SYS,SYS-C,NOGATE}/p{k}/<item>_K4.npz + _log.json
    python sys_belief2.py --table [--quick]         ->  tables/sys_belief2.csv (quick: sys_quick/sys_belief2_quick.csv)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import argparse, json, sys, time
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief as SB              # noqa: E402

H = E.H
OO = E.OO
N = E.N
POINTS = (0, 2, 8)
TAUS = [round(0.05 * i, 2) for i in range(1, 20)]
FOLDS = range(5)
NS = 3


def rates(d, y):
    d, y = np.asarray(d, float), np.asarray(y, float)
    return float((d * y).sum() / y.sum()), float((d * (1 - y)).sum() / (1 - y).sum())


def choose(vals):
    """vals: list of (tau, H, F) -> (tau_SYS, tau_SYSC)"""
    best = max(vals, key=lambda v: (v[1] - v[2], v[0]))[0]
    feas = [v for v in vals if v[2] <= 0.05]
    cons = max(feas, key=lambda v: (v[1], v[0]))[0] if feas else max(TAUS)
    return best, cons


def run_point(point, quick):
    t0 = time.time()
    G = json.load(open(OO + '/sys/features_A0FIX_p%d.json' % point))
    rows = G['rows']
    its = E.items_for(point)
    assert G['set_hash'] == E.set_hash(its)
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
    split = {(o['scene'], o['object']): o['split'] for o in P if o['method'] == 'FROZEN'}
    for r in rows:
        assert (split[(r['scene'], r['object'])] == 'visible') == (r['s'] == 'mover')
    fold = {r['scene']: r['fold'] for r in rows}
    vis = {(r['scene'], r['object']): split[(r['scene'], r['object'])] == 'visible' for r in rows}
    # ---- tau per held-out fold
    tau = {}
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for j in FOLDS:
            tr = [r for r in rows if r['fold'] != j]
            nest = G['nested'][str(j)]
            g = np.array([nest['%s|%d' % (r['scene'], r['object'])][0] for r in tr])
            v = np.array([vis[(r['scene'], r['object'])] for r in tr])
            y = np.array([r['y'] for r in tr])
            vals = []
            for t in TAUS:
                h, f = rates(v | (g >= t), y)
                vals.append((t, h, f))
            ts, tc = choose(vals)
            tau[j] = dict(SYS=ts, **{'SYS-C': tc})
            for t, h, f in vals:
                fh.write(json.dumps(dict(time=time.strftime('%F %T'), method='SYS2', point=point, fold=j, tau=t, H=h, F=f,
                                         n_train_pins=len(tr), quick=quick, chosen_SYS=t == ts, chosen_SYS_C=t == tc,
                                         source='code/sys_belief2.py')) + '\n')
    print('p%d tau per fold' % point, tau, flush=True)
    scenes = sorted(fold)
    if quick:
        scenes = [s for f in FOLDS for s in [x for x in scenes if fold[x] == f][:2]]
    base = OO + ('/sys_quick/belief2' if quick else '/sys/belief2')
    for v in ('SYS', 'SYS-C', 'NOGATE'):
        os.makedirs(base + '/%s/p%d' % (v, point), exist_ok=True)
    logs = {v: {} for v in ('SYS', 'SYS-C', 'NOGATE')}
    for s in scenes:
        rs = [r for r in rows if r['scene'] == s]
        it = its[s]
        d0 = C.prep_item(it, rs, 'A0FIX')
        nk = len(rs)
        M = d0['A'][:N, :nk] > 0.5                       # (members, pins) moved indicator, harness rule
        w = d0['w']
        g = np.array([r['p_star'] for r in rs])
        v = np.array([vis[(s, r['object'])] for r in rs])
        item = d0['item']
        for name in ('SYS', 'SYS-C'):
            t = tau[fold[s]][name]
            dvec = (v | (g >= t)).astype(int)
            mis = (M != dvec[None].astype(bool)).sum(1)
            mn = int(mis.min()); at = np.where(mis == mn)[0]
            sub = SB.sys4(w[at], SB.SEED, item)
            idx = at[sub]
            np.savez(base + '/%s/p%d/%s_K4.npz' % (name, point, item), position=d0['P'][idx], quaternion=d0['Q'][idx],
                     member_index=idx, min_mismatch=mn, n_at_min=len(at), d=dvec, g=g, tau=t,
                     objects=np.array([r['object'] for r in rs]), weight=np.full(SB.K4, 1.0 / SB.K4))
            logs[name][item] = dict(scene=s, fold=fold[s], tau=t, min_mismatch=mn, n_at_min=int(len(at)),
                                    distinct=int(len(set(idx.tolist()))), members=idx.tolist(), n_pins=nk, d_sum=int(dvec.sum()))
        idx = SB.sys4(w, SB.SEED, item)
        np.savez(base + '/NOGATE/p%d/%s_K4.npz' % (point, item), position=d0['P'][idx], quaternion=d0['Q'][idx], member_index=idx,
                 weight=np.full(SB.K4, 1.0 / SB.K4))
        logs['NOGATE'][item] = dict(scene=s, fold=fold[s], members=idx.tolist(), distinct=int(len(set(idx.tolist()))))
    for name, lg in logs.items():
        json.dump(dict(point=point, quick=quick, seed=SB.SEED, tau_per_fold={str(j): tau[j] for j in FOLDS}, items=lg),
                  open(base + '/%s/p%d/_log.json' % (name, point), 'w'), indent=0)
    for name in ('SYS', 'SYS-C'):
        L = logs[name].values()
        print('p%d %s mean min mismatch %.3f, recordings with <4 members at min %d, K4 with <4 distinct %d / %d' % (
            point, name, np.mean([x['min_mismatch'] for x in L]), sum(x['n_at_min'] < 4 for x in L), sum(x['distinct'] < 4 for x in L), len(L)))
    print('p%d FINISHED %.0fs' % (point, time.time() - t0), flush=True)


# ------------------------------------------------------------------------------------------------- table
def video_set(k):
    fold = {s: int(v) for s, v in json.load(open(E.FOLDS))['fold'].items()}

    def read_p(path):
        d = json.load(open(path))
        return {(q.rsplit('|', 1)[0], int(q.rsplit('|', 1)[1])) for q in d['p'] if d['K_per_pin'][q] == NS}
    lora = set()
    for K in FOLDS:
        x = read_p(OO + '/T3/lora_full_f%d_p%d.json' % (K, k))
        assert all(fold[q[0]] == K for q in x)
        lora |= x
    base = read_p(OO + '/T3/video_s012_p%d.json' % k)
    R = json.load(open(OO + '/T3/readout_real.json'))['pins']
    real = {(s, int(o)) for s, dd in R.items() for o in dd}
    return lora & base & real


def shares(path, truth, floor, n):
    z = np.load(path)
    fc = dict(position=z['position'][:n], quaternion=z['quaternion'][:n], weight=np.full(n, 1.0 / n))
    return {r['object']: r['p'] for r in H.score_item(fc, truth, floor) if r['role'] == 2}


def agg(X, idx):
    """X (S, 4): per recording [sum s moved, n moved, sum s stayed, n stayed]"""
    S = X[idx].sum(-2) if idx is not None else X.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        h, f = S[..., 0] / S[..., 1], S[..., 2] / S[..., 3]
    dp = norm.ppf((S[..., 0] + .5) / (S[..., 1] + 1)) - norm.ppf((S[..., 2] + .5) / (S[..., 3] + 1))
    return np.stack([h, f, dp], -1)


def run_table(quick):
    base = OO + ('/sys_quick/belief2' if quick else '/sys/belief2')
    naive = OO + ('/sys_quick/naive' if quick else '/sys/naive')
    floor = H.d_floor()
    hdr = ('point,pin_set,subset,row,n_rec,n_moved,n_stayed,H,H_lo,H_hi,F,F_lo,F_hi,dprime,d_lo,d_hi,'
           'video_H_forecast,video_F_forecast')
    lines, dlines = [hdr], ['point,pin_set,subset,diff,dH,dH_lo,dH_hi,dF,dF_lo,dF_hi']
    for k in POINTS:
        its = E.items_for(k)
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], o['object']): o for o in P if o['method'] == 'FROZEN'}
        logS = json.load(open(base + '/SYS/p%d/_log.json' % k))['items']
        scenes = sorted(v['scene'] for v in logS.values())
        S = {}                                                   # row -> {(scene, object): s}
        for s in scenes:
            it = its[s]; truth = dict(np.load(it['sealed'])); item = it['item']
            for row, path in (('SYS', base + '/SYS/p%d/%s_K4.npz' % (k, item)), ('SYS-C', base + '/SYS-C/p%d/%s_K4.npz' % (k, item)),
                              ('NOGATE', base + '/NOGATE/p%d/%s_K4.npz' % (k, item)), ('NAIVE', naive + '/p%d/%s_K4.npz' % (k, item))):
                for n, suf in ((4, ''), (3, '_K3')):
                    for o, p in shares(path, truth, floor, n).items():
                        S.setdefault(row + suf, {})[(s, o)] = p
            for row in ('SYS', 'SYS-C'):
                z = np.load(base + '/%s/p%d/%s_K4.npz' % (row, k, item))
                for o, dv in zip(z['objects'].tolist(), z['d'].tolist()):
                    S.setdefault(row + '-d', {})[(s, o)] = float(dv)
        keys_all = sorted(S['SYS'])
        assert set(keys_all) == {q for q in fr if q[0] in set(scenes)}
        vset = video_set(k)
        for pset, keys in (('all1008', keys_all), ('video1007', [q for q in keys_all if q in vset])):
            for subset in ('all', 'not_seen_moving'):
                ks = [q for q in keys if subset == 'all' or fr[q]['split'] == 'undecided']
                recs = sorted({q[0] for q in ks})
                ri = {s: i for i, s in enumerate(recs)}
                idx = np.random.default_rng(0).integers(0, len(recs), size=(10000, len(recs)))
                X = {}
                for row, sv in S.items():
                    A = np.zeros((len(recs), 4))
                    for q in ks:
                        y = fr[q]['outcome'] == 1
                        a = A[ri[q[0]]]
                        if y:
                            a[0] += sv[q]; a[1] += 1
                        else:
                            a[2] += sv[q]; a[3] += 1
                    X[row] = A
                for row in ('SYS', 'SYS-C', 'NOGATE', 'NAIVE', 'SYS_K3', 'SYS-C_K3', 'NOGATE_K3', 'NAIVE_K3', 'SYS-d', 'SYS-C-d'):
                    pt = agg(X[row], None); bs = agg(X[row], idx)
                    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                    nm, nst = int(X[row][:, 1].sum()), int(X[row][:, 3].sum())
                    lines.append('%d,%s,%s,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
                        k, pset, subset, row, len(recs), nm, nst, pt[0], lo[0], hi[0], pt[1], lo[1], hi[1], pt[2], lo[2], hi[2],
                        0.145 + 0.619 * pt[0], 0.145 + 0.619 * pt[1]))
                for suf in ('', '_K3'):
                    for a, b in (('SYS', 'NAIVE'), ('SYS', 'NOGATE'), ('SYS-C', 'NAIVE')):
                        pt = agg(X[a + suf], None) - agg(X[b + suf], None)
                        bs = agg(X[a + suf], idx) - agg(X[b + suf], idx)
                        lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                        dlines.append('%d,%s,%s,%s - %s,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f' % (
                            k, pset, subset, a + suf, b + suf, pt[0], lo[0], hi[0], pt[1], lo[1], hi[1]))
        print('p%d done' % k, flush=True)
    out = (OO + '/sys_quick/sys_belief2_quick.csv') if quick else (OO + '/tables/sys_belief2.csv')
    txt = '\n'.join(lines) + '\n\n# paired differences (planning columns above are forecasts, not results)\n' + '\n'.join(dlines) + '\n'
    open(out, 'w').write(txt)
    print(txt)
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, choices=list(POINTS)); ap.add_argument('--table', action='store_true')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    if a.table:
        run_table(a.quick)
    else:
        run_point(a.point, a.quick)


if __name__ == '__main__':
    main()
