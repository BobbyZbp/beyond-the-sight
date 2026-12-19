"""RULEGATE (methods/rulegate.md, written before this ran): movement-test rule adapted from Twin-in-the-Loop, K = 4 samples by
the SYS min-mismatch draw. CPU only; reads TRAIN dev only; edits nothing existing.
    python sys_rulegate.py           -> sys/belief2/RULEGATE/p{0,2,8}/<item>_K4.npz, tables/sys_rulegate.csv
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief as SB              # noqa: E402
import sys_belief2 as S2             # noqa: E402

H = E.H
OO = E.OO
N = E.N
POINTS = (0, 2, 8)
MOVE_M, MOVE_DEG = 0.02, 5.0         # Twin-in-the-Loop Supp. B movement test (printed values)


def qangle(q1, q2):
    q1, q2 = np.asarray(q1, float), np.asarray(q2, float)
    d = np.abs(np.sum(q1 * q2, -1)) / (np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(d, 0, 1)))


def build(point):
    G = json.load(open(OO + '/sys/features_A0FIX_p%d.json' % point))
    rows = G['rows']; its = E.items_for(point)
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
    split = {(o['scene'], o['object']): o['split'] for o in P if o['method'] == 'FROZEN'}
    out = OO + '/sys/belief2/RULEGATE/p%d' % point
    os.makedirs(out, exist_ok=True)
    log = {}
    for s in sorted({r['scene'] for r in rows}):
        rs = [r for r in rows if r['scene'] == s]
        it = its[s]; g = dict(np.load(it['seen']))
        d0 = C.prep_item(it, rs, 'A0FIX')
        w = d0['w']; mstar = int(np.argmax(w))
        dvec, why = [], []
        for r in rs:
            k = r['col']
            if split[(s, r['object'])] == 'visible':
                dvec.append(1); why.append('seen moving'); continue
            pl, ql = E.last_valid(g, k)
            if pl is None:
                dvec.append(0); why.append('no valid look pose'); continue
            dp = float(np.linalg.norm(d0['P'][mstar, k] - pl)); da = float(qangle(d0['Q'][mstar, k], ql))
            dvec.append(int(dp >= MOVE_M or da >= MOVE_DEG)); why.append('m* moves %.4f m %.2f deg' % (dp, da))
        dvec = np.array(dvec)
        M = d0['A'][:N, :len(rs)] > 0.5
        mis = (M != dvec[None].astype(bool)).sum(1)
        mn = int(mis.min()); at = np.where(mis == mn)[0]
        idx = at[SB.sys4(w[at], SB.SEED, d0['item'])]
        np.savez(out + '/%s_K4.npz' % d0['item'], position=d0['P'][idx], quaternion=d0['Q'][idx], member_index=idx, min_mismatch=mn,
                 n_at_min=len(at), d=dvec, mstar=mstar, objects=np.array([r['object'] for r in rs]), weight=np.full(SB.K4, 1.0 / SB.K4))
        log[d0['item']] = dict(scene=s, mstar=mstar, d=dvec.tolist(), why=why, min_mismatch=mn, n_at_min=int(len(at)),
                               distinct=int(len(set(idx.tolist()))), members=idx.tolist())
    json.dump(dict(point=point, rule='methods/rulegate.md', items=log), open(out + '/_log.json', 'w'), indent=0)
    L = log.values()
    print('p%d RULEGATE mean min mismatch %.3f, <4 at min %d, <4 distinct %d / %d, d share %.3f' % (
        point, np.mean([x['min_mismatch'] for x in L]), sum(x['n_at_min'] < 4 for x in L), sum(x['distinct'] < 4 for x in L), len(L),
        np.mean([v for x in L for v in x['d']])), flush=True)


def table():
    floor = H.d_floor()
    lines = ['point,pin_set,subset,row,n_rec,n_moved,n_stayed,H,H_lo,H_hi,F,F_lo,F_hi,dprime,d_lo,d_hi,video_H_forecast,video_F_forecast']
    dl = ['point,pin_set,subset,diff,dH,dH_lo,dH_hi,dF,dF_lo,dF_hi,d_dprime,lo,hi']
    for k in POINTS:
        its = E.items_for(k)
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], o['object']): o for o in P if o['method'] == 'FROZEN'}
        scenes = sorted(its)
        S = {}
        for s in scenes:
            it = its[s]; truth = dict(np.load(it['sealed'])); item = it['item']
            for row, path in (('RULEGATE_K3', OO + '/sys/belief2/RULEGATE/p%d/%s_K4.npz' % (k, item)),
                              ('SYS_K3', OO + '/sys/belief2/SYS/p%d/%s_K4.npz' % (k, item)),
                              ('NAIVE_K3', OO + '/sys/naive/p%d/%s_K4.npz' % (k, item))):
                for o, p in S2.shares(path, truth, floor, 3).items():
                    S.setdefault(row, {})[(s, o)] = p
            for row, path in (('RULEGATE-d', OO + '/sys/belief2/RULEGATE/p%d/%s_K4.npz' % (k, item)),
                              ('SYS-d', OO + '/sys/belief2/SYS/p%d/%s_K4.npz' % (k, item))):
                z = np.load(path)
                for o, dv in zip(z['objects'].tolist(), z['d'].tolist()):
                    S.setdefault(row, {})[(s, o)] = float(dv)
        vset = S2.video_set(k)
        keys = sorted(q for q in S['SYS_K3'] if q in vset)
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
            for row in ('RULEGATE_K3', 'RULEGATE-d', 'SYS_K3', 'SYS-d', 'NAIVE_K3'):
                pt = S2.agg(X[row], None); bs = S2.agg(X[row], idx)
                lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                lines.append('%d,video1007,%s,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
                    k, subset, row, len(recs), int(X[row][:, 1].sum()), int(X[row][:, 3].sum()), pt[0], lo[0], hi[0], pt[1], lo[1], hi[1],
                    pt[2], lo[2], hi[2], 0.145 + 0.619 * pt[0], 0.145 + 0.619 * pt[1]))
            for a_, b_ in (('SYS_K3', 'RULEGATE_K3'), ('RULEGATE_K3', 'NAIVE_K3')):
                pt = S2.agg(X[a_], None) - S2.agg(X[b_], None); bs = S2.agg(X[a_], idx) - S2.agg(X[b_], idx)
                lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                dl.append('%d,video1007,%s,%s - %s,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f' % (
                    k, subset, a_, b_, pt[0], lo[0], hi[0], pt[1], lo[1], hi[1], pt[2], lo[2], hi[2]))
    txt = '\n'.join(lines) + '\n\n# paired differences (samples 0-2, bootstrap over recordings 10,000 default_rng(0))\n' + '\n'.join(dl) + '\n'
    open(OO + '/tables/sys_rulegate.csv', 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    for k in POINTS:
        build(k)
    table()
