"""Night of Dec 18 (decision.md C70, items E1 and E2). EXPLORATORY, development recordings only (126 bowling), CPU, stored files only.
Readings of ambiguous points: tables/night/E1E2_choices_written_before_computing.md (written before any number).
Inputs = the post-fix inputs of tables/postfix/R2_coverage.csv (results_r123.py r2): sys_belief_m.run_point(k) with SM.OO = devfix/oo,
BTS_DEV_RUNS = deps/stage0_v3/ROLEFIX_T8. Golden check first: SYS-M state coverage@4 .365 / .564 and particle upper bound .913 / .897.
Writes (refuses to overwrite) tables/night/e1_control.csv, e1_coverage_at_k.csv, e2_selfknowledge.csv, e2_per_recording.csv.
    PYTHONPATH= OMP_NUM_THREADS=2 BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8 $B/env/rfr/bin/python code/night_e1_e2.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import csv, sys
import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
DATA = OO + '/devfix/oo'
OUT = os.environ.get('NIGHT_OUT', OO + '/tables/night')   # override only for a verifier's rerun into a fresh folder
sys.path.insert(0, OO + '/code')
import egb as E               # noqa: E402
assert E.DEV_RUNS == B + '/deps/stage0_v3/ROLEFIX_T8', 'set BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8'
import sys_belief_m as SM     # noqa: E402
import pr8_sampler as P8      # noqa: E402
import pr1b_coverage as P1B   # noqa: E402
SM.OO = DATA                  # as results_r123.state_ctx in post-fix mode

POINTS = (0, 2)
KS = (1, 2, 4, 8, 16)
NB = 10000
NSET = 1000
# R2_coverage.csv cells (4 decimals). The card's '.564' is a double rounding of R2's 0.5635 (= 71/126 = .56349, which rounds to .563):
# the check compares with R2's printed 4-decimal value (|diff| < 5e-5), which also reproduces .365 / .913 / .897 to 3 decimals.
GOLD = {0: dict(cov4=.3651, ub=.9127), 2: dict(cov4=.5635, ub=.8968)}
QS = (.25, .50, .75)


def wcsv(name, rows):
    f = OUT + '/' + name
    assert not os.path.exists(f), 'refuse to overwrite ' + f
    with open(f, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print('wrote', f, len(rows), 'rows')


def boot_idx(n):
    return np.random.default_rng(0).integers(0, n, size=(NB, n))


def pct(v):
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def g3(x):
    return '%.4f' % x


def build_g6(k):
    """re-run the sampler order of sys_belief_m.run_point for each recording (same code path), returns {scene: G6}"""
    import json
    import cmr as C
    import sys_belief2 as S2
    its = E.items_for(k)
    rows = json.load(open(DATA + '/sys/belief3/features_A0_p%d.json' % k))['rows']
    out = {}
    for s in sorted(its):
        it = its[s]; item = it['item']
        rs = [x for x in rows if x['scene'] == s]
        g = np.array([float(x['p_star']) for x in rs])
        vis = np.array([x['s'] == 'mover' for x in rs]); und = ~vis
        d0 = C.prep_item(it, rs, 'A0')
        N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5; w = d0['w']
        z = np.load(DATA + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item))
        G = P8.groups(M, w)
        og, noval = P8.order_g(G, M, w, g, und, vis, 1)
        f1 = int(z['member_index'][0]); kb1 = M[f1].tobytes()
        g1 = [m for m in G if M[m[0]].tobytes() == kb1][0]
        G6 = [np.r_[f1, g1[g1 != f1]]] + [G[gi] for gi in og if M[G[gi][0]].tobytes() != kb1]
        out[s] = (G6, M, w)
    return out


def auroc_counts(u, c, cnt):
    """AUROC of u for c == 0 (P(u_bad > u_good), ties 1/2) under multiplicities cnt (B, n)"""
    S = (u[:, None] > u[None, :]).astype(float) + 0.5 * (u[:, None] == u[None, :])
    bad, good = (c == 0), (c == 1)
    Sbg = S[np.ix_(bad, good)]
    cb, cg = cnt[:, bad], cnt[:, good]
    num = np.einsum('bi,ij,bj->b', cb, Sbg, cg)
    den = cb.sum(1) * cg.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def main():
    os.makedirs(OUT, exist_ok=True)
    rngB = np.random.default_rng(0)
    E1c, E1k, E2s, E2r = [], [], [], []
    for k in POINTS:
        R = SM.run_point(k)
        recs = sorted(R); n = len(recs)
        import json
        fold = {}
        for x in json.load(open(DATA + '/sys/belief3/features_A0_p%d.json' % k))['rows']:
            fold.setdefault(x['scene'], int(x['fold']))
        # ---- golden: method state coverage@4 and particle upper bound (R2 definitions)
        cov4 = np.array([float((R[s]['M'][R[s]['D'][('SYS-M', 4)]][:, R[s]['sel']] == R[s]['y'][R[s]['sel']][None]).all(1).any()) for s in recs])
        ub = np.array([float(((R[s]['M'][:, R[s]['sel']] != R[s]['y'][R[s]['sel']][None]).sum(1) == 0).any()) for s in recs])
        print('GOLDEN +%d: method state coverage@4 %.4f (target %.3f), particles %.4f (target %.3f)' % (k, cov4.mean(), GOLD[k]['cov4'], ub.mean(), GOLD[k]['ub']))
        if abs(cov4.mean() - GOLD[k]['cov4']) >= 5e-5 or abs(ub.mean() - GOLD[k]['ub']) >= 5e-5:
            sys.exit('GOLDEN CHECK FAILED at +%d: stop' % k)
        G6s = build_g6(k)
        # sampler order rebuilt here must give the stored SYS-M K = 4 members
        for s in recs:
            G6 = G6s[s][0]
            assert np.array_equal(P8.take(G6, range(len(G6)), 4)[0], R[s]['D'][('SYS-M', 4)]), s
        # ---- base rates per fold (scored, not seen moving objects, other four folds)
        und_y = {s: R[s]['y'][R[s]['sel'] & ~R[s]['vis']] for s in recs}
        pbase = {}
        for f in range(5):
            yy = np.concatenate([und_y[s] for s in recs if fold[s] != f])
            pbase[f] = float(yy.mean())
        hits = {('METHOD', K): np.zeros(n) for K in KS}
        hits.update({('NAIVE', K): np.zeros(n) for K in KS})
        hits.update({('B', K): np.zeros(n) for K in KS})
        A, Bc, nout_l, c1 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        uu = np.zeros(n)
        for i, s in enumerate(recs):
            r = R[s]; sel = r['sel']; M = r['M']; w = r['w']; y = r['y'][sel]
            Ms = M[:, sel]; vis_s = r['vis'][sel]; und_s = ~vis_s; nu = int(und_s.sum())
            assert y[vis_s].all()
            outs = {x.tobytes() for x in Ms}
            n_out = len(outs)
            n_out_valid = len({x.tobytes() for x in Ms if x[vis_s].all()})
            a = min(1.0, n_out / 2.0 ** nu)
            # outcome space on the not-seen-moving scored objects
            p = pbase[fold[s]]
            codes = np.arange(2 ** nu)
            bits = ((codes[:, None] >> np.arange(nu)[None]) & 1).astype(bool)
            pr = np.prod(np.where(bits, p, 1 - p), 1); pr = pr / pr.sum()
            tcode = int((y[und_s].astype(int) << np.arange(nu)).sum())

            def chance(m):
                m = min(m, 2 ** nu)
                if m >= 2 ** nu:
                    return 1.0
                return float(np.mean([tcode in rngB.choice(2 ** nu, size=m, replace=False, p=pr) for _ in range(NSET)]))
            b = chance(n_out)
            for K in KS:
                hits[('B', K)][i] = chance(K)
            G6 = G6s[s][0]
            for K in KS:
                idx, _ = P8.take(G6, range(len(G6)), K)
                hits[('METHOD', K)][i] = float((Ms[idx] == y[None]).all(1).any())
                hits[('NAIVE', K)][i] = float((Ms[P1B.draw_b(w, r['item'], K)] == y[None]).all(1).any())
            assert hits[('METHOD', 4)][i] == cov4[i]
            # E2
            mass = np.asarray(r['mass']['SYS-M'], float)
            share = mass.max() / mass.sum() if mass.sum() > 0 else np.nan
            u = 1 - share
            c = float((Ms[r['D'][('SYS-M', 4)][0]] == y).all())
            A[i], Bc[i], nout_l[i], uu[i], c1[i] = a, b, n_out, u, c
            E1c.append(dict(point='+%d' % k, scene=s, item=r['item'], fold=fold[s], n_scored=int(sel.sum()), n_seen_moving_scored=int(vis_s.sum()),
                            n_not_seen_moving=nu, n_true_moved=int(y.sum()), n_out=n_out, n_out_valid=n_out_valid, outcome_space=2 ** nu,
                            chance_A=g3(a), base_rate_other_folds=g3(p), chance_B=g3(b), particles_hold_truth=int(ub[i]),
                            method_cov_K4=int(cov4[i])))
            E2r.append(dict(point='+%d' % k, scene=s, item=r['item'], fold=fold[s], n_groups=len(mass), n_groups_nonzero=int((mass > 0).sum()),
                            top_group_share=g3(share), u=g3(u), c_future1_exact=int(c), cov_K4=int(cov4[i])))
        idx = boot_idx(n)
        # E1 summary rows
        for nm, v in (('particles_hold_truth (upper bound)', ub), ('chance_A', A), ('chance_B (n_out random outcomes)', Bc),
                      ('particles minus chance_B', ub - Bc), ('n_out', nout_l)):
            lo, hi = pct(v[idx].mean(1))
            E1k.append(dict(point='+%d' % k, row='SUMMARY', K='', quantity=nm, value=g3(v.mean()), lo=g3(lo), hi=g3(hi),
                            median=g3(np.median(v)), note='mean over %d recordings; recording bootstrap 10,000, default_rng(0)' % n))
        gap = ub.mean() - Bc.mean()
        E1k.append(dict(point='+%d' % k, row='READING', K='', quantity='|particles - chance_B| <= .15 ?', value=g3(abs(gap)), lo='', hi='',
                        median='', note='within .15 -> bound uninformative' if abs(gap) <= .15 else 'not within .15 -> print bound with B beside it'))
        for row in ('METHOD', 'NAIVE', 'B'):
            for K in KS:
                v = hits[(row, K)]; lo, hi = pct(v[idx].mean(1))
                E1k.append(dict(point='+%d' % k, row=row, K=K, quantity='coverage@K', value=g3(v.mean()), lo=g3(lo), hi=g3(hi), median='',
                                note={'METHOD': "sampler order (S6 of PR8, = SYS-M at K<=4), state level, scored objects",
                                      'NAIVE': 'P1B.draw_b(w, item, K) systematic weighted draw (not nested in K)',
                                      'B': 'expected share of 1,000 random K-sets from the other-fold base rate'}[row]))
        # E2 summary
        cnt = np.stack([np.bincount(ix, minlength=n) for ix in idx]).astype(float)
        au = auroc_counts(uu, c1, cnt[:1] * 0 + 1)[0]
        aub = auroc_counts(uu, c1, cnt)
        ndrop = int(np.isnan(aub).sum())
        alo, ahi = pct(aub)
        E2s.append(dict(point='+%d' % k, quantity='AUROC of u for c = 0', subset='all', n=n, value=g3(au), lo=g3(alo), hi=g3(ahi),
                        note='%d resamples dropped (one class)' % ndrop))
        for nm, v in (('accuracy of future 1 (c)', c1), ('coverage@4', cov4), ('u', uu)):
            lo, hi = pct(v[idx].mean(1))
            E2s.append(dict(point='+%d' % k, quantity=nm, subset='all', n=n, value=g3(v.mean()), lo=g3(lo), hi=g3(hi), note=''))
        order = np.lexsort((np.array(recs), uu))
        for q in QS:
            m = int(round(q * n)); sub = order[:m]
            for nm, v in (('accuracy of future 1 (c)', c1), ('coverage@4', cov4)):
                E2s.append(dict(point='+%d' % k, quantity=nm, subset='most confident %d%%' % int(q * 100), n=m, value=g3(v[sub].mean()),
                                lo='', hi='', note='lowest u first; max u in subset %.4f' % uu[sub].max()))
        print('+%d: particles %.3f  A %.3f  B %.3f  AUROC %.3f [%.3f, %.3f]' % (k, ub.mean(), A.mean(), Bc.mean(), au, alo, ahi))
    wcsv('e1_control.csv', E1c)
    wcsv('e1_coverage_at_k.csv', E1k)
    wcsv('e2_selfknowledge.csv', E2s)
    wcsv('e2_per_recording.csv', E2r)


if __name__ == '__main__':
    main()
