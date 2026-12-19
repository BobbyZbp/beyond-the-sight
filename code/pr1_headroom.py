"""PR1 headroom probe (task card cards/PR1_probe_headroom.md; decision.md C22). PROBE, exploratory, TRAIN dev only, CPU only,
single process. Reads stored files only; writes only tables/pr1_headroom.csv (+ stdout). Changes no existing file.
Oracle ladder at state level, per-sample H / F / d-prime (+0.5 correction), samples 0-2 (K3, the C17 convention; K4 secondary):
  L0 NAIVE (stored sys/naive)  L1 SYS (stored sys/belief3/SYS)
  L2 ORACLE-GATE: d = truth moved-vector over the sampler's scored pins, then the SYS3 sampler unchanged (min mismatch over the
     1000 A0 members, sys4 seed 0 by A0 weight among the members at the minimum; zero weight -> uniform)
  L3 ORACLE-MEMBER: one member per recording, min mismatch to truth, ties -> largest A0 weight (all samples = that member)
  L4 TRUTH (H 1, F 0)
Bootstrap: recordings, 10,000, numpy default_rng(0), one index matrix per (point, subset) shared by every row and every step.
Checks: (1) golden = tables/sys_belief3.csv video1007 K3 rows for SYS and NAIVE; (2) the re-run sampler with the stored d gives
the stored member_index / min_mismatch / n_at_min; (3) SYS shares from the member matrix equal the shares from stored samples.
    PYTHONPATH=$B/deps/code/rfr-v2-stage0 $B/env/rfr/bin/python pr1_headroom.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json, sys
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief as SB              # noqa: E402
import sys_belief2 as S2             # noqa: E402

H = E.H
OO = E.OO
POINTS = (0, 2, 8)
BOOT = 10000
GOLD = {(0, 'SYS'): (0.6065, 0.1908, 1.1427), (0, 'NAIVE'): (0.4829, 0.2577, 0.6065),
        (2, 'SYS'): (0.7644, 0.1793, 1.6345), (2, 'NAIVE'): (0.7577, 0.2248, 1.4516),
        (8, 'SYS'): (0.9198, 0.0543, 2.9948), (8, 'NAIVE'): (0.9148, 0.1091, 2.5921)}
LADDER = ('L0_NAIVE', 'L1_SYS', 'L2_ORACLE_GATE', 'L3_ORACLE_MEMBER', 'L4_TRUTH')


def ball_dist(g, k):
    """distance of object k's last valid look position to the ball's observed path (ray from first to last valid ball pose)"""
    b = [j for j in range(len(g['role'])) if g['role'][j] == 1]
    pk, _ = E.last_valid(g, k)
    if not b or pk is None:
        return np.nan
    ok = np.where(g['valid'][:, b[0]])[0]
    if len(ok) < 2:
        return np.nan
    a, c = g['position'][ok[0], b[0]], g['position'][ok[-1], b[0]]
    u = c - a; n = np.linalg.norm(u)
    if n < 1e-6:
        return float(np.linalg.norm(pk - c))
    u = u / n; t = max(0.0, float((pk - a) @ u))
    return float(np.linalg.norm(pk - (a + t * u)))


def rel_table(p, o, nb=10):
    p, o = np.asarray(p, float), np.asarray(o, float)
    b = np.minimum((p * nb).astype(int), nb - 1); N = len(p); ob = o.mean()
    tab, res, rel = [], 0.0, 0.0
    for i in range(nb):
        m = b == i
        if not m.any():
            tab.append((i, 0, np.nan, np.nan)); continue
        nk = m.sum(); fk = p[m].mean(); okk = o[m].mean()
        res += nk * (okk - ob) ** 2; rel += nk * (fk - okk) ** 2
        tab.append((i, int(nk), fk, okk))
    return float(np.mean((p - o) ** 2)), res / N, rel / N, ob * (1 - ob), tab


def main():
    floor = H.d_floor()
    out = ['# PR1 headroom ladder (PROBE, exploratory; state level, per-sample shares; code/pr1_headroom.py)',
           'section,point,subset,row,K,n_rec,n_moved,n_stayed,H,H_lo,H_hi,F,F_lo,F_hi,dprime,d_lo,d_hi,joint_acc,j_lo,j_hi']
    steps = ['section,point,subset,step,K,dH,dH_lo,dH_hi,dF,dF_lo,dF_hi,d_dprime,lo,hi,d_err_moved,d_err_stayed']
    extra = ['section,point,item,value']
    gold_ok = True
    summary = {}
    for k in POINTS:
        its = E.items_for(k)
        R = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % k))
        rows = R['rows']
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
        vset = S2.video_set(k)
        S = {}            # row -> K -> {(s,o): share}
        J = {}            # row -> {s: sample-0 joint correct}
        cov, err_rows, chk2, chk3 = [], [], 0, 0.0
        for s in sorted(its):
            it = its[s]; item = it['item']; truth = dict(np.load(it['sealed']))
            g = dict(np.load(it['seen']))
            rs = [r for r in rows if r['scene'] == s]
            objs = [int(r['object']) for r in rs]
            y = np.array([int(r['y']) for r in rs])
            for r in rs:
                assert float(r['y']) == float(fr[(s, int(r['object']))]['outcome'])
            sel = [j for j, o in enumerate(objs) if (s, o) in vset]
            # stored rows
            for row, pat in (('L0_NAIVE', OO + '/sys/naive/p%d/%s_K4.npz'), ('L1_SYS', OO + '/sys/belief3/SYS/p%d/%s_K4.npz')):
                for n in (3, 4, 1):
                    sh = S2.shares(pat % (k, item), truth, floor, n)
                    for j in sel:
                        S.setdefault(row, {}).setdefault(n, {})[(s, objs[j])] = sh[objs[j]]
                sh1 = S[row][1]
                J.setdefault(row, {})[s] = float(all((sh1[(s, objs[j])] >= 0.5) == bool(y[j]) for j in sel))
            # members
            d0 = C.prep_item(it, rs, 'A0')
            N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5; w = d0['w']
            z = np.load(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item))
            assert [int(o) for o in z['objects']] == objs

            def sampler(dvec):
                mis = (M != dvec[None].astype(bool)).sum(1)
                mn = int(mis.min()); at = np.where(mis == mn)[0]
                zw = bool(w[at].sum() <= 0)
                idx = at[SB.sys4(np.ones(len(at)) if zw else w[at], SB.SEED, item)]
                return idx, mn, at, mis
            idx, mn, at, _ = sampler(z['d'])
            chk2 += int(not (np.array_equal(idx, z['member_index']) and mn == int(z['min_mismatch']) and len(at) == int(z['n_at_min'])))
            for j in sel:
                chk3 = max(chk3, abs(M[idx[:3], j].mean() - S['L1_SYS'][3][(s, objs[j])]))
            # L2 oracle gate
            idx2, mn2, at2, mis2 = sampler(y)
            # L3 oracle member: min mismatch, ties -> largest weight
            m3 = at2[int(np.argmax(w[at2]))]
            for row, mem in (('L2_ORACLE_GATE', idx2), ('L3_ORACLE_MEMBER', np.full(4, m3)), ('L4_TRUTH', None)):
                for n in (3, 4, 1):
                    for j in sel:
                        v = float(y[j]) if mem is None else float(M[mem[:n], j].mean())
                        S.setdefault(row, {}).setdefault(n, {})[(s, objs[j])] = v
                J.setdefault(row, {})[s] = 1.0 if mem is None else float(all(M[mem[0], j] == bool(y[j]) for j in sel))
            cov.append(dict(scene=s, min_mis=mn2, n_at_min=len(at2), n_pins=len(rs), fold=rs[0]['fold']))
            for j in sel:
                r = rs[j]
                err_rows.append(dict(key=(s, objs[j]), y=int(y[j]), split=fr[(s, objs[j])]['split'], f=int(r['f']),
                                     dball=ball_dist(g, r['col']), dmove=float(r['d']), g=float(r['p_star']), q=float(r['q'])))
        print('+%d check2 sampler re-run mismatching recordings: %d / %d; check3 max |share(M) - share(stored)| SYS = %.2e'
              % (k, chk2, len(its), chk3), flush=True)
        extra.append('check,%d,sampler_rerun_mismatch_recordings,%d' % (k, chk2))
        extra.append('check,%d,max_abs_share_member_matrix_vs_stored,%.3g' % (k, chk3))
        # coverage
        mm = np.array([c['min_mis'] for c in cov])
        extra.append('coverage,%d,share_rec_some_member_zero_mismatch,%.4f' % (k, (mm == 0).mean()))
        for v in (0, 1, 2, 3):
            extra.append('coverage,%d,n_rec_min_mismatch_%s,%d' % (k, v if v < 3 else '3plus', (mm == v).sum() if v < 3 else (mm >= 3).sum()))
        extra.append('coverage,%d,mean_min_mismatch,%.4f' % (k, mm.mean()))
        extra.append('coverage,%d,mean_n_members_at_min,%.2f' % (k, np.mean([c['n_at_min'] for c in cov])))
        # ladder per subset
        ER = {e['key']: e for e in err_rows}
        for subset in ('all', 'not_seen_moving'):
            ks = [q for q in sorted(ER) if subset == 'all' or ER[q]['split'] == 'undecided']
            recs = sorted({q[0] for q in ks}); ri = {s: i for i, s in enumerate(recs)}
            bidx = np.random.default_rng(0).integers(0, len(recs), size=(BOOT, len(recs)))
            for n in (3, 4):
                X = {}
                for row in LADDER:
                    A = np.zeros((len(recs), 4))
                    for q in ks:
                        a = A[ri[q[0]]]; sv = S[row][n][q]
                        if ER[q]['y'] == 1:
                            a[0] += sv; a[1] += 1
                        else:
                            a[2] += sv; a[3] += 1
                    X[row] = A
                    pt = S2.agg(A, None); bs = S2.agg(A, bidx)
                    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                    jv = np.array([J[row][s] for s in recs]) if subset == 'all' else None
                    jt = (jv.mean(), *np.percentile(jv[bidx].mean(1), [2.5, 97.5])) if jv is not None else (np.nan,) * 3
                    out.append('ladder,%d,%s,%s,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
                        k, subset, row, n, len(recs), A[:, 1].sum(), A[:, 3].sum(), pt[0], lo[0], hi[0], pt[1], lo[1], hi[1],
                        pt[2], lo[2], hi[2], *jt))
                    summary[(k, subset, row, n)] = pt
                    if subset == 'all' and n == 3 and row in ('L0_NAIVE', 'L1_SYS'):
                        gd = GOLD[(k, row[3:])]
                        ok = all(abs(round(a_, 4) - b_) < 1e-9 for a_, b_ in zip(pt, gd))
                        gold_ok &= ok
                        print('GOLDEN +%d %s H %.4f F %.4f d %.4f (target %.4f %.4f %.4f) %s' % (k, row, *pt, *gd, 'equal' if ok else 'DIFFERENT'))
                        extra.append('golden,%d,%s,H %.4f F %.4f d %.4f target %.4f %.4f %.4f %s' % (k, row, *pt, *gd, 'equal' if ok else 'different'))
                for a_, b_ in zip(LADDER[:-1], LADDER[1:]):
                    pt = S2.agg(X[b_], None) - S2.agg(X[a_], None)
                    bs = S2.agg(X[b_], bidx) - S2.agg(X[a_], bidx)
                    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                    em = (X[a_][:, 1].sum() - X[a_][:, 0].sum()) - (X[b_][:, 1].sum() - X[b_][:, 0].sum())
                    es = X[a_][:, 2].sum() - X[b_][:, 2].sum()
                    steps.append('step,%d,%s,%s->%s,%d,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%.1f,%.1f' % (
                        k, subset, a_, b_, n, pt[0], lo[0], hi[0], pt[1], lo[1], hi[1], pt[2], lo[2], hi[2], em, es))
        # calibration of g and q on objects not seen moving
        und = [e for e in err_rows if e['split'] == 'undecided']
        for name, key in (('gate_g', 'g'), ('physics_p', 'q')):
            br, res, rel, unc, tab = rel_table([e[key] for e in und], [e['y'] for e in und])
            extra.append('calib,%d,%s_n_brier_resolution_reliability_uncertainty,%d %.4f %.4f %.4f %.4f' % (k, name, len(und), br, res, rel, unc))
            for i, nk, fk, okk in tab:
                extra.append('calib_bin,%d,%s_bin%d_[%.1f-%.1f)_n_meanp_obs,%d %.3f %.3f' % (k, name, i, i / 10, (i + 1) / 10, nk, fk, okk))
        # where SYS errs (K3 shares): per-object expected error = 1 - s (moved) or s (stayed)
        tot = sum((1 - S['L1_SYS'][3][e['key']]) if e['y'] else S['L1_SYS'][3][e['key']] for e in err_rows)
        fq = np.percentile(sorted({e['f'] for e in err_rows}), [33.3, 66.7])
        groups = {
            'seen_moving': lambda e: e['split'] == 'visible', 'not_seen_moving': lambda e: e['split'] == 'undecided',
            'ballpath_lt0.10m': lambda e: e['dball'] < 0.10, 'ballpath_0.10-0.30m': lambda e: 0.10 <= e['dball'] < 0.30,
            'ballpath_0.30-0.60m': lambda e: 0.30 <= e['dball'] < 0.60, 'ballpath_ge0.60m': lambda e: e['dball'] >= 0.60,
            'ballpath_unknown': lambda e: not np.isfinite(e['dball']),
            'framesleft_le%d' % fq[0]: lambda e: e['f'] <= fq[0], 'framesleft_%d-%d' % (fq[0], fq[1]): lambda e: fq[0] < e['f'] <= fq[1],
            'framesleft_gt%d' % fq[1]: lambda e: e['f'] > fq[1]}
        for gname, fn in groups.items():
            es = [e for e in err_rows if fn(e)]
            mv = [e for e in es if e['y']]; st = [e for e in es if not e['y']]
            miss = sum(1 - S['L1_SYS'][3][e['key']] for e in mv); fa = sum(S['L1_SYS'][3][e['key']] for e in st)
            extra.append('errsplit,%d,%s_nmoved_nstayed_missrate_farate_shareOfErrors,%d %d %.3f %.3f %.3f' % (
                k, gname, len(mv), len(st), miss / len(mv) if mv else np.nan, fa / len(st) if st else np.nan, (miss + fa) / tot))
        extra.append('errsplit,%d,first_vs_chain_hit,not derivable: A0 members store end states only (traj files exist for 14 naive / 12 SYS K4 items at +0 only)' % k)
    open(OO + '/tables/pr1_headroom.csv', 'w').write('\n'.join(out) + '\n\n' + '\n'.join(steps) + '\n\n' + '\n'.join(extra) + '\n')
    print('\n'.join(out)); print('\n'.join(steps)); print('\n'.join(extra))
    print('golden', 'ALL EQUAL' if gold_ok else 'SOME DIFFERENT')


if __name__ == '__main__':
    main()
