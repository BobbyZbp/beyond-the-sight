"""SYS3: the system's belief on teacher A0 (decision.md C13; procedure C6 unchanged; task card A4). Written 2026-12-11 PST
before any SYS3 number existed. CPU only, single process per call; reads TRAIN dev only; edits nothing existing.
  gate   egb.features('A0', k) + egb.crossfit on all 126 recordings (fit on the other 4 layout folds); NESTED fits per held-out
         fold j (other-fold recordings predicted by fits on the remaining 3 folds). Check: p* equals T2/egb/features_A0_p{k}.json.
  d      seen moving (FROZEN split 'visible') -> 1, else 1[g >= tau].
  tau    per point and held-out fold on the other 4 folds with the nested gate values; grid 0.05..0.95 step 0.05;
         SYS = max (H - F), SYS-C = max H s.t. F <= 0.05 (none -> largest tau); ties -> larger tau (sys_belief2.choose).
         Every (fold, point, tau, H, F) -> logs/method_variants.jsonl, method "SYS3".
  K4     whole A0 members (the A0 file, no persistence member): mismatch = #scored pins whose harness moved indicator differs from
         d; systematic draw (seed 0, sys_belief.sys4) by A0 weight among the members at the minimum. Declared before running:
         if every member at the minimum has weight 0, the draw is uniform among them (logged as zero_weight_at_min).
    python sys_belief3.py --point 0|2|8    -> sys/belief3/{SYS,SYS-C}/p{k}/<item>_K4.npz + _log.json, sys/belief3/features_A0_p{k}.json
    python sys_belief3.py --table          -> tables/sys_belief3.csv
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import argparse, copy, json, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief as SB              # noqa: E402
import sys_belief2 as S2             # noqa: E402

H = E.H
OO = E.OO
POINTS = (0, 2, 8)
BASE = OO + '/sys/belief3'


def gate(point):
    its, rows = E.features('A0', point)
    coefs = E.crossfit(rows)
    nested = {}
    for fo in range(5):
        sub = [copy.deepcopy(r) for r in rows if r['fold'] != fo]
        for r in sub:
            for k in ('p_star', 'pf_star', 'p_platt', 'pf_platt'):
                r.pop(k, None)
        E.crossfit(sub)
        nested[fo] = {'%s|%d' % (r['scene'], r['object']): (r['p_star'], r['pf_star']) for r in sub}
    R = json.load(open(OO + '/T2/egb/features_A0_p%d.json' % point))
    assert R['set_hash'] == E.set_hash(its)
    m = {(r['scene'], r['object']): r for r in R['rows']}
    chk = max(abs(m[(r['scene'], r['object'])]['p_star'] - r['p_star']) for r in rows)
    os.makedirs(BASE, exist_ok=True)
    json.dump(dict(teacher='A0', point=point, set_hash=E.set_hash(its), coefs=coefs, rows=rows, nested={str(k): v for k, v in nested.items()},
                   max_abs_diff_vs_T2_egb_features_A0=chk), open(BASE + '/features_A0_p%d.json' % point, 'w'), indent=0)
    print('gate A0 p%d pins %d, max |p* - T2/egb A0 p*| = %s' % (point, len(rows), chk), flush=True)
    return its, rows, nested


def run_point(point):
    t0 = time.time()
    its, rows, nested = gate(point)
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
    split = {(o['scene'], o['object']): o['split'] for o in P if o['method'] == 'FROZEN'}
    vis = {(r['scene'], r['object']): split[(r['scene'], r['object'])] == 'visible' for r in rows}
    assert all(vis[(r['scene'], r['object'])] == (r['s'] == 'mover') for r in rows)
    fold = {r['scene']: r['fold'] for r in rows}
    tau = {}
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for j in range(5):
            tr = [r for r in rows if r['fold'] != j]
            g = np.array([nested[j]['%s|%d' % (r['scene'], r['object'])][0] for r in tr])
            v = np.array([vis[(r['scene'], r['object'])] for r in tr]); y = np.array([r['y'] for r in tr])
            vals = [(t,) + S2.rates(v | (g >= t), y) for t in S2.TAUS]
            ts, tc = S2.choose(vals)
            tau[j] = {'SYS': ts, 'SYS-C': tc}
            for t, h, f in vals:
                fh.write(json.dumps(dict(time=time.strftime('%F %T'), method='SYS3', teacher='A0', point=point, fold=j, tau=t, H=h, F=f,
                                         n_train_pins=len(tr), chosen_SYS=t == ts, chosen_SYS_C=t == tc, source='code/sys_belief3.py')) + '\n')
    print('p%d tau per fold' % point, tau, flush=True)
    logs = {'SYS': {}, 'SYS-C': {}}
    for name in logs:
        os.makedirs(BASE + '/%s/p%d' % (name, point), exist_ok=True)
    for s in sorted(fold):
        rs = [r for r in rows if r['scene'] == s]
        d0 = C.prep_item(its[s], rs, 'A0')
        N0 = len(d0['w'])
        M = d0['A'][:N0, :len(rs)] > 0.5
        w = d0['w']; g = np.array([r['p_star'] for r in rs]); v = np.array([vis[(s, r['object'])] for r in rs])
        for name in logs:
            t = tau[fold[s]][name]
            dvec = (v | (g >= t)).astype(int)
            mis = (M != dvec[None].astype(bool)).sum(1)
            mn = int(mis.min()); at = np.where(mis == mn)[0]
            zw = bool(w[at].sum() <= 0)
            idx = at[SB.sys4(np.ones(len(at)) if zw else w[at], SB.SEED, d0['item'])]
            np.savez(BASE + '/%s/p%d/%s_K4.npz' % (name, point, d0['item']), position=d0['P'][idx], quaternion=d0['Q'][idx],
                     member_index=idx, min_mismatch=mn, n_at_min=len(at), d=dvec, g=g, tau=t,
                     objects=np.array([r['object'] for r in rs]), weight=np.full(SB.K4, 1.0 / SB.K4))
            logs[name][d0['item']] = dict(scene=s, fold=fold[s], tau=t, min_mismatch=mn, n_at_min=int(len(at)), zero_weight_at_min=zw,
                                          distinct=int(len(set(idx.tolist()))), members=idx.tolist(), n_pins=len(rs), d_sum=int(dvec.sum()))
    for name, lg in logs.items():
        json.dump(dict(point=point, teacher='A0', seed=SB.SEED, tau_per_fold={str(j): tau[j] for j in range(5)}, items=lg),
                  open(BASE + '/%s/p%d/_log.json' % (name, point), 'w'), indent=0)
        L = lg.values()
        print('p%d %s mean min mismatch %.3f, <4 at min %d, <4 distinct %d, zero-weight-at-min %d / %d' % (
            point, name, np.mean([x['min_mismatch'] for x in L]), sum(x['n_at_min'] < 4 for x in L), sum(x['distinct'] < 4 for x in L),
            sum(x['zero_weight_at_min'] for x in L), len(L)), flush=True)
    print('p%d FINISHED %.0fs' % (point, time.time() - t0), flush=True)


SAMPLE_ROWS = {'SYS': BASE + '/SYS/p%d/%s_K4.npz', 'SYS-C': BASE + '/SYS-C/p%d/%s_K4.npz', 'NAIVE': OO + '/sys/naive/p%d/%s_K4.npz',
               'SYSFIX': OO + '/sys/belief2/SYS/p%d/%s_K4.npz', 'SYSFIX-C': OO + '/sys/belief2/SYS-C/p%d/%s_K4.npz',
               'NOGATEFIX': OO + '/sys/belief2/NOGATE/p%d/%s_K4.npz', 'RULEGATE': OO + '/sys/belief2/RULEGATE/p%d/%s_K4.npz'}
DIFFS = (('SYS', 'NAIVE'), ('SYS-C', 'NAIVE'), ('SYS', 'SYSFIX'), ('SYS', 'RULEGATE'))


def run_table():
    floor = H.d_floor()
    lines = ['point,pin_set,subset,row,n_rec,n_moved,n_stayed,H,H_lo,H_hi,F,F_lo,F_hi,dprime,d_lo,d_hi,video_H_forecast,video_F_forecast']
    dl = ['point,pin_set,subset,diff,dH,dH_lo,dH_hi,dF,dF_lo,dF_hi,d_dprime,lo,hi']
    for k in POINTS:
        its = E.items_for(k)
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], o['object']): o for o in P if o['method'] == 'FROZEN'}
        S = {}
        for s in sorted(its):
            it = its[s]; truth = dict(np.load(it['sealed'])); item = it['item']
            for row, pat in SAMPLE_ROWS.items():
                for n, suf in ((4, ''), (3, '_K3')):
                    for o, p in S2.shares(pat % (k, item), truth, floor, n).items():
                        S.setdefault(row + suf, {})[(s, o)] = p
            for row in ('SYS', 'SYS-C'):
                z = np.load(SAMPLE_ROWS[row] % (k, item))
                for o, dv in zip(z['objects'].tolist(), z['d'].tolist()):
                    S.setdefault(row + '-d', {})[(s, o)] = float(dv)
        keys_all = sorted(S['SYS'])
        assert set(keys_all) == set(fr)
        vset = S2.video_set(k)
        for pset, keys in (('all1008', keys_all), ('video1007', [q for q in keys_all if q in vset])):
            for subset in ('all', 'not_seen_moving'):
                ks = [q for q in keys if subset == 'all' or fr[q]['split'] == 'undecided']
                recs = sorted({q[0] for q in ks}); ri = {s: i for i, s in enumerate(recs)}
                idx = np.random.default_rng(0).integers(0, len(recs), size=(10000, len(recs)))
                X = {}
                for row, sv in S.items():
                    A = np.zeros((len(recs), 4))
                    for q in ks:
                        a = A[ri[q[0]]]
                        if fr[q]['outcome'] == 1:
                            a[0] += sv[q]; a[1] += 1
                        else:
                            a[2] += sv[q]; a[3] += 1
                    X[row] = A
                order = [r + suf for suf in ('_K3', '') for r in SAMPLE_ROWS] + ['SYS-d', 'SYS-C-d']
                for row in order:
                    pt = S2.agg(X[row], None); bs = S2.agg(X[row], idx)
                    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                    lines.append('%d,%s,%s,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
                        k, pset, subset, row, len(recs), int(X[row][:, 1].sum()), int(X[row][:, 3].sum()), pt[0], lo[0], hi[0],
                        pt[1], lo[1], hi[1], pt[2], lo[2], hi[2], 0.145 + 0.619 * pt[0], 0.145 + 0.619 * pt[1]))
                for suf in ('_K3', ''):
                    for a_, b_ in DIFFS:
                        pt = S2.agg(X[a_ + suf], None) - S2.agg(X[b_ + suf], None)
                        bs = S2.agg(X[a_ + suf], idx) - S2.agg(X[b_ + suf], idx)
                        lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                        dl.append('%d,%s,%s,%s - %s,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f' % (
                            k, pset, subset, a_ + suf, b_ + suf, pt[0], lo[0], hi[0], pt[1], lo[1], hi[1], pt[2], lo[2], hi[2]))
        print('p%d done' % k, flush=True)
    txt = ('\n'.join(lines) + '\n\n# paired differences (bootstrap over recordings 10,000 default_rng(0)); SYSFIX/SYSFIX-C/NOGATEFIX = '
           'sys/belief2 SYS/SYS-C/NOGATE (A0FIX, earlier session, not reproducible here; decision.md C13); planning columns are forecasts\n'
           + '\n'.join(dl) + '\n')
    open(OO + '/tables/sys_belief3.csv', 'w').write(txt)
    print('wrote tables/sys_belief3.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, choices=list(POINTS)); ap.add_argument('--table', action='store_true')
    a = ap.parse_args()
    run_table() if a.table else run_point(a.point)


if __name__ == '__main__':
    main()
