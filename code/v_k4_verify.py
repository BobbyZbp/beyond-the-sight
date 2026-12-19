"""V-K4: fresh verifier's own recomputation of the K4 perfect-model check (decision.md C76). EXPLORATORY, development only (126),
CPU, one process, stored particles only. Does NOT import k4_perfect_model.py. Loading copied in spirit from night_e1_e2 / sys_belief_m:
egb.items_for + cmr.prep_item (teacher A0), gate rows devfix/oo/sys/belief3/features_A0_p*.json, sampler order as build_g6.
    PYTHONPATH= BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8 $B/env/rfr/bin/python code/v_k4_verify.py > probes/k4/v_k4_stdout.txt
Writes nothing but stdout.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import json, sys
import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
DATA = OO + '/devfix/oo'
sys.path.insert(0, OO + '/code')
import egb as E                      # noqa: E402
assert E.DEV_RUNS == B + '/deps/stage0_v3/ROLEFIX_T8'
import cmr as C                      # noqa: E402
import sys_belief2 as S2             # noqa: E402
import pr8_sampler as P8             # noqa: E402

NDRAW = 200


def dev_ids():
    ids = []
    for f in range(5):
        ids += [l.strip() for l in open(OO + '/devfix/recordings_fold%d.txt' % f) if l.strip()]
    assert len(ids) == len(set(ids)) == 126
    return sorted(ids)


def auc(s, y):
    """Mann-Whitney AUC, ties 1/2"""
    s = np.asarray(s, float); y = np.asarray(y, bool)
    order = np.argsort(s, kind='mergesort'); ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    npos = y.sum(); nneg = len(y) - npos
    return (ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def load(k):
    its = E.items_for(k)
    F = json.load(open(DATA + '/sys/belief3/features_A0_p%d.json' % k))
    rows = F['rows']; coefs = F['coefs']
    vset = S2.video_set(k)
    out = {}
    for s in sorted(its):
        it = its[s]; item = it['item']
        rs = [x for x in rows if x['scene'] == s]
        objs = [int(x['object']) for x in rs]
        y = np.array([int(x['y']) for x in rs]).astype(bool)
        g = np.array([float(x['p_star']) for x in rs])
        vis = np.array([x['s'] == 'mover' for x in rs]); und = ~vis
        sel = np.array([(s, o) in vset for o in objs])
        d0 = C.prep_item(it, rs, 'A0')
        N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5; w = d0['w']
        z = np.load(DATA + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item))
        assert [int(o) for o in z['objects']] == objs
        G = P8.groups(M, w)
        og, noval = P8.order_g(G, M, w, g, und, vis, 1)
        f1 = int(z['member_index'][0]); kb1 = M[f1].tobytes()
        g1 = [m for m in G if M[m[0]].tobytes() == kb1][0]
        G6 = [np.r_[f1, g1[g1 != f1]]] + [G[gi] for gi in og if M[G[gi][0]].tobytes() != kb1]
        fut = {K: P8.take(G6, range(len(G6)), K)[0] for K in (1, 4, 16)}
        assert int(fut[4][0]) == f1, s  # future 1 = stored sample 0 (the stored SYS-M K = 4 set is this same take(), see sys_belief_m.run_point)
        out[s] = dict(y=y, sel=sel, und=und, vis=vis, M=M, w=w, fut=fut,
                      q=np.array([x['q'] for x in rs]), pp=np.array([x['p_platt'] for x in rs]),
                      fold=np.array([int(x['fold']) for x in rs]))
    return out, coefs


def platt(share, fold, coefs):
    qq = np.clip(share, 1e-3, 1 - 1e-3); lg = np.log(qq / (1 - qq))
    a = np.array([coefs['platt|moved|fold%d' % f]['w'][0] for f in fold]); b = np.array([coefs['platt|moved|fold%d' % f]['w'][1] for f in fold])
    return 1 / (1 + np.exp(-(a + b * lg)))


def summ(v):
    v = np.asarray(v)
    return '%.4f [%.4f, %.4f]' % (v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5))


def main():
    ids = dev_ids()
    for k in (0, 2):
        R, coefs = load(k)
        recs = sorted(R); assert recs == ids
        P = {s: R[s]['sel'] & R[s]['und'] for s in recs}
        y = np.concatenate([R[s]['y'][P[s]] for s in recs])
        share = {s: R[s]['w'] @ R[s]['M'].astype(float) for s in recs}
        dq = max(np.abs(share[s] - R[s]['q']).max() for s in recs)
        sh = np.concatenate([share[s][P[s]] for s in recs])
        pp = np.concatenate([R[s]['pp'][P[s]] for s in recs])
        fo = np.concatenate([R[s]['fold'][P[s]] for s in recs])
        pl_obs = platt(sh, fo, coefs)
        dpl = np.abs(pl_obs - pp).max()
        print('== +%d: recordings %d, pins sel&und %d, moved %d; max|w.M - q| %.2g; max|platt(q) - stored p_platt| %.2g; sum w ~1: %s'
              % (k, len(recs), len(y), y.sum(), dq, dpl, all(abs(R[s]['w'].sum() - 1) < 1e-9 for s in recs)))
        print('   observed AUC: stored p_platt %.4f | raw share %.4f | my platt %.4f' % (auc(pp, y), auc(sh, y), auc(pl_obs, y)))
        for K in (1, 4, 16):
            cs = np.mean([float((R[s]['M'][R[s]['fut'][K]][:, R[s]['sel']] == R[s]['y'][R[s]['sel']][None]).all(1).any()) for s in recs])
            cu = np.mean([float((R[s]['M'][R[s]['fut'][K]][:, P[s]] == R[s]['y'][P[s]][None]).all(1).any()) for s in recs])
            print('   observed coverage K=%d: on sel %.4f | on sel&und %.4f' % (K, cs, cu))
        ub = np.mean([float((R[s]['M'][:, P[s]] == R[s]['y'][P[s]][None]).all(1).any()) for s in recs])
        print('   particles hold truth on sel&und: %.4f' % ub)
        # reliability (full share vs real y)
        bins = np.minimum((sh * 10).astype(int), 9)
        print('   reliability: bin n mean_share moved_rate')
        for b in range(10):
            m = bins == b
            if m.any():
                print('     %d  %4d  %.3f  %.3f' % (b, m.sum(), sh[m].mean(), y[m].mean()))
        print('   overall mean share %.3f, moved rate %.3f' % (sh.mean(), y.mean()))
        for seed in (0, 1):
            for mode in ('weight', 'uniform'):
                rng = np.random.default_rng(seed)
                A, Ap, Cv = [], [], {K: [] for K in (1, 4, 16)}
                nfull = 0
                for d in range(NDRAW):
                    ss, tt, sp = [], [], []
                    cov = {K: [] for K in (1, 4, 16)}
                    for s in recs:
                        r = R[s]; N = len(r['w'])
                        j = int(rng.choice(N, p=r['w'])) if mode == 'weight' else int(rng.integers(N))
                        t = r['M'][j]
                        if 1 - r['w'][j] < 1e-12:
                            loo = share[s]; nfull += 1
                        else:
                            loo = (share[s] - r['w'][j] * t) / (1 - r['w'][j])
                        ss.append(loo[P[s]]); tt.append(t[P[s]]); sp.append(r['fold'][P[s]])
                        for K in (1, 4, 16):
                            cov[K].append(float((r['M'][r['fut'][K]][:, P[s]] == t[P[s]][None]).all(1).any()))
                    ss = np.concatenate(ss); tt = np.concatenate(tt)
                    A.append(auc(ss, tt)); Ap.append(auc(platt(ss, np.concatenate(sp), coefs), tt))
                    for K in (1, 4, 16):
                        Cv[K].append(np.mean(cov[K]))
                A = np.array(A)
                print('   seed %d %-7s A_pm raw %s | platt %s | frac draws <= obs raw %.3f (ties 1/2) | full-share fallbacks %d'
                      % (seed, mode, summ(A), summ(Ap), np.mean((A < auc(sh, y)) + 0.5 * (A == auc(sh, y))), nfull))
                print('                  C_pm K=1 %s  K=4 %s  K=16 %s' % (summ(Cv[1]), summ(Cv[4]), summ(Cv[16])))
        sys.stdout.flush()


if __name__ == '__main__':
    main()
