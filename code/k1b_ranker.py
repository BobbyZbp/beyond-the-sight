"""CARD K1b (decision.md C74a): the bowling half of CARD K1 (oov2/DIRECTIONS_1218.md, C73), run AFTER K1 stopped at its cube gate.
Copied from code/k1_ranker.py (bowling stages only; the cube stages are not copied, the cube transfer is not run).
EXPLORATORY, development recordings only (126 bowling), CPU, one process, stored files only; nothing re-simulated. Every number UNVERIFIED.
Bars and readings: probes/k1b/BARS_k1b.md (written before computing). Stages, one invocation each, in this order:
    prep-bowling | gate0 | selftest | gate2 | main [0|2] | table
    PYTHONPATH= OMP_NUM_THREADS=2 BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8 $B/env/rfr/bin/python code/k1b_ranker.py <stage>
Intermediate results go to K1B_SCR (session scratchpad); new file written: tables/k1b_ranker.csv (table). Refuses to overwrite.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import copy, csv, json, pickle, sys, time
import numpy as np
from scipy.optimize import minimize

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
DATA = OO + '/devfix/oo'
SCR = os.environ.get('K1B_SCR', '/tmp/claude-115815/s/063536345239/scratchpad/k1b')
TOUT = os.environ.get('K1B_TABLES', OO + '/tables')
BASE_FIXED = {0: .3651, 2: .5635}   # BARS_k1b: BASE = S6 (as K1 fixed it, verified V_K1)
GOLD_PINS0 = (1007, 399)            # +0: scored pins not seen moving, of which moved
sys.path.insert(0, OO + '/code')
POINTS = (0, 2)
NB = 10000
NSET = 1000
NPERM = 200
MOVE = 0.02
GOLD = {0: dict(cov4=.3651, ub=.9127), 2: dict(cov4=.5635, ub=.8968)}
FEATS = ('log_w', 'count_share', 'gate_ll', 'n_movers', 'min_disp_movers', 'med_disp_movers', 'max_disp_nonmovers', 'frames_left_x_movers')
CTRL = (0, 2)          # control (i): log summed weight, gate log-likelihood


def jsave(obj, name):
    os.makedirs(SCR, exist_ok=True)
    json.dump(obj, open(SCR + '/' + name, 'w'), indent=1, default=float)


def pload(name):
    return pickle.load(open(SCR + '/' + name, 'rb'))


def psave(obj, name):
    os.makedirs(SCR, exist_ok=True)
    pickle.dump(obj, open(SCR + '/' + name, 'wb'))


def bidx(n):
    return np.random.default_rng(0).integers(0, n, size=(NB, n))


def ci(v):
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ------------------------------------------------------------------------------------------------ shared pieces
def P8():
    import pr8_sampler
    return pr8_sampler


def feats(G, M, w, g, und, disp, fleft):
    """(nG, 8) features over objects not seen moving (BARS R5, A1.7)"""
    lg1, lg0 = np.log(np.clip(g, 1e-9, 1 - 1e-9)), np.log(np.clip(1 - g, 1e-9, 1 - 1e-9))
    N = len(w)
    X = np.zeros((len(G), 8))
    for i, m in enumerate(G):
        mv = M[m[0]]
        sw = w[m].sum()
        ll = float((mv[und] * lg1[und] + (~mv[und]) * lg0[und]).sum())
        dg = (w[m][:, None] * disp[m]).sum(0) / sw if sw > 0 else disp[m].mean(0)
        mov, non = und & mv, und & ~mv
        nm = int(mov.sum())
        X[i] = [np.log(max(sw, 1e-6)), len(m) / N, ll, nm,
                dg[mov].min() / MOVE if nm else 0.0, np.median(dg[mov]) / MOVE if nm else 0.0,
                dg[non].max() / MOVE if non.any() else 0.0, fleft * nm]
    return X


def gate_ll(G, M, g, und):
    lg1, lg0 = np.log(np.clip(g, 1e-9, 1 - 1e-9)), np.log(np.clip(1 - g, 1e-9, 1 - 1e-9))
    return np.array([float((M[m[0]][und] * lg1[und] + (~M[m[0]][und]) * lg0[und]).sum()) for m in G])


def order_by(G, w, score, valid):
    """validity first (all valid if none is), then score desc, then heaviest first member, then lower index (as order_g)"""
    v = valid if valid.any() else np.ones_like(valid)
    return sorted(range(len(G)), key=lambda i: (-int(v[i]), -score[i], -w[G[i][0]], G[i][0]))


def hit(M, idx, y, cols):
    if not cols.any():
        return 1.0
    return float((M[idx][:, cols] == y[cols][None]).all(1).any())


# ------------------------------------------------------------------------------------------------ conditional logit
FITLOG = []           # max |gradient| at the optimum, one per fit


def clogit_obj(Xs, labs, b, C=1.0):
    """plain (loop) objective for the self-test"""
    v = 0.5 * b @ b
    for X, L in zip(Xs, labs):
        z = X @ b
        v += C * (np.log(np.exp(z).sum()) - np.log(np.exp(z[L]).sum()))
    return v


def fit_clogit(Xs, labs, C=1.0):
    """Xs: list of (nG_r, p) standardised candidate features; labs: list of bool masks (truth groups). Returns beta."""
    X = np.concatenate(Xs); L = np.concatenate(labs)
    seg = np.repeat(np.arange(len(Xs)), [len(x) for x in Xs])
    nr = len(Xs); p = X.shape[1]

    def f(b):
        z = X @ b
        mx = np.full(nr, -np.inf); np.maximum.at(mx, seg, z)
        e = np.exp(z - mx[seg])
        den = np.bincount(seg, e, nr)
        num = np.bincount(seg, e * L, nr)
        val = C * float((np.log(den) - np.log(num)).sum()) + 0.5 * b @ b
        pa = e / den[seg]; pl = e * L / num[seg]
        gr = C * ((pa - pl)[:, None] * X).sum(0) + b
        return val, gr
    r = minimize(f, np.zeros(p), jac=True, method='L-BFGS-B', options=dict(maxiter=1000, gtol=1e-9))
    gmax = float(np.abs(f(r.x)[1]).max())
    FITLOG.append(gmax)
    assert r.success or gmax < 1e-4, ('clogit fit did not converge', r.message, gmax)
    return r.x


class Ranker:
    def __init__(self, cols=None):
        self.cols = cols

    def fit(self, Xs, labs):
        Xs = [x if self.cols is None else x[:, self.cols] for x in Xs]
        A = np.concatenate(Xs)
        self.mu, self.sd = A.mean(0), A.std(0)
        self.sd[self.sd == 0] = 1
        self.b = fit_clogit([(x - self.mu) / self.sd for x in Xs], labs)
        return self

    def score(self, X):
        X = X if self.cols is None else X[:, self.cols]
        return ((X - self.mu) / self.sd) @ self.b


def stage_selftest():
    """BARS_k1b B4: tests of the copied code; no real outcome label is used"""
    from sklearn.linear_model import LogisticRegression
    PP = P8()
    out = {}
    rng = np.random.default_rng(123)
    # 1 gradient of the vectorised objective vs finite differences, and objective vs the plain loop
    Xs = [rng.normal(size=(rng.integers(2, 9), 4)) for _ in range(30)]
    labs = []
    for X in Xs:
        L = np.zeros(len(X), bool); L[rng.choice(len(X), size=rng.integers(1, 3), replace=False)] = True; labs.append(L)
    X = np.concatenate(Xs); L = np.concatenate(labs); seg = np.repeat(np.arange(len(Xs)), [len(x) for x in Xs]); nr = len(Xs)
    def fv(b):
        z = X @ b; mx = np.full(nr, -np.inf); np.maximum.at(mx, seg, z); e = np.exp(z - mx[seg])
        den = np.bincount(seg, e, nr); num = np.bincount(seg, e * L, nr)
        return float((np.log(den) - np.log(num)).sum()) + 0.5 * b @ b
    b0 = rng.normal(size=4)
    num_g = np.array([(fv(b0 + 1e-6 * np.eye(4)[i]) - fv(b0 - 1e-6 * np.eye(4)[i])) / 2e-6 for i in range(4)])
    bh = fit_clogit(Xs, labs)
    # analytic gradient at b0, through the same code path (fit_clogit's f is local: recompute here)
    z = X @ b0; mx = np.full(nr, -np.inf); np.maximum.at(mx, seg, z); e = np.exp(z - mx[seg])
    den = np.bincount(seg, e, nr); num = np.bincount(seg, e * L, nr)
    an_g = ((e / den[seg] - e * L / num[seg])[:, None] * X).sum(0) + b0
    out['grad_fd_maxdiff'] = float(np.abs(num_g - an_g).max())
    out['obj_vec_vs_loop'] = float(abs(fv(b0) - clogit_obj(Xs, labs, b0)))
    out['fit_is_min'] = bool(all(clogit_obj(Xs, labs, bh) <= clogit_obj(Xs, labs, bh + 1e-3 * d) for d in np.vstack([np.eye(4), -np.eye(4)])))
    # 2 two-candidate case == sklearn logistic regression on differences, C = 1, no intercept
    Xs2 = [rng.normal(size=(2, 3)) for _ in range(400)]
    bt = np.array([1.0, -2.0, .5])
    labs2 = []
    for X2 in Xs2:
        p = np.exp(X2 @ bt); p /= p.sum(); L2 = np.zeros(2, bool); L2[rng.choice(2, p=p)] = True; labs2.append(L2)
    b2 = fit_clogit(Xs2, labs2)
    dX = np.array([x[l][0] - x[~l][0] for x, l in zip(Xs2, labs2)]); yy = np.ones(len(dX))
    flip = np.arange(len(dX)) % 2 == 1; dX[flip] *= -1; yy[flip] = 0
    sk = LogisticRegression(C=1.0, fit_intercept=False, tol=1e-12, max_iter=10000).fit(dX, yy).coef_[0]
    out['vs_sklearn_maxdiff'] = float(np.abs(b2 - sk).max())
    # 3 planted beta recovered (many recordings, varying candidate counts)
    bt3 = np.array([1.5, -1.0, 0.0, 0.7])
    Xs3, labs3 = [], []
    for _ in range(4000):
        X3 = rng.normal(size=(rng.integers(3, 30), 4)); p = np.exp(X3 @ bt3); p /= p.sum()
        L3 = np.zeros(len(X3), bool); L3[rng.choice(len(X3), p=p)] = True; Xs3.append(X3); labs3.append(L3)
    b3 = fit_clogit(Xs3, labs3)
    out['planted'] = bt3.tolist(); out['recovered'] = b3.tolist(); out['planted_maxdiff'] = float(np.abs(b3 - bt3).max())
    # Ranker standardisation: scores invariant to feature affine shifts (up to order), cols subset
    Xs4 = [x * 3 + 7 for x in Xs3[:500]]
    r1 = Ranker().fit(Xs3[:500], labs3[:500]); r2 = Ranker().fit(Xs4, labs3[:500])
    out['rank_affine_invariant'] = bool(all(np.array_equal(np.argsort(-r1.score(a)), np.argsort(-r2.score(b))) for a, b in zip(Xs3[:50], Xs4[:50])))
    # 4 features on a toy: 3 objects (object 0 seen moving), 4 particles
    M = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 1]], bool); w = np.array([.4, .2, .3, .1])
    disp = np.array([[.05, .03, .001], [.05, .05, .002], [.05, .01, .004], [.0, .0, .08]])
    g = np.array([.9, .6, .2]); und = np.array([False, True, True])
    G = PP.groups(M, w)
    Xt = feats(G, M, w, g, und, disp, 5.0)
    i1 = [i for i, m in enumerate(G) if M[m[0]].tolist() == [True, True, False]][0]
    dg = (.4 * disp[0] + .2 * disp[1]) / .6
    exp1 = [np.log(.6), 2 / 4, np.log(.6) + np.log(.8), 1, dg[1] / .02, dg[1] / .02, dg[2] / .02, 5.0]
    out['feats_toy_maxdiff'] = float(np.abs(Xt[i1] - np.array(exp1)).max())
    i0 = [i for i, m in enumerate(G) if M[m[0]].tolist() == [True, False, False]][0]
    exp0 = [np.log(.3), 1 / 4, np.log(.4) + np.log(.8), 0, 0, 0, max(.01, .004) / .02, 0]
    out['feats_toy0_maxdiff'] = float(np.abs(Xt[i0] - np.array(exp0)).max())
    out['gate_ll_eq_feat3'] = float(np.abs(gate_ll(G, M, g, und) - Xt[:, 2]).max())
    # 5 on real recordings (no labels): order_by(log w + gate ll) == order_g(T = 1); FSUP / JW sanity
    Bw = pload('bowling.pkl')
    for k in POINTS:
        D = Bw[k]['D']; A = bowling_arms(D, k)
        eq = 0; nz = 0
        for s in sorted(D):
            a = A[s]; sw = np.array([D[s]['w'][m].sum() for m in a['G']]); nz += int((sw == 0).sum())
            with np.errstate(divide='ignore'):
                sc = np.where(sw > 0, np.log(np.where(sw > 0, sw, 1)), -np.inf) + gate_ll(a['G'], D[s]['M'], D[s]['g'], a['und'])
            eq += int(order_by(a['G'], D[s]['w'], sc, a['valid']) == a['og'])
        out['order_eq_order_g_p%d' % k] = '%d/%d' % (eq, len(D)); out['zero_weight_groups_p%d' % k] = nz
        out['outer_refit_maxdiff_p%d' % k] = Bw[k]['max_abs_outer_refit']
        out['disp_gt_2cm_not_moved_p%d' % k] = Bw[k]['n_disp_gt_2cm_not_moved']
        out['ok_order_p%d' % k] = eq == len(D)
    out['all_ok'] = bool(out['grad_fd_maxdiff'] < 1e-4 and out['obj_vec_vs_loop'] < 1e-8 and out['fit_is_min'] and out['vs_sklearn_maxdiff'] < 1e-4
                         and out['planted_maxdiff'] < .15 and out['rank_affine_invariant'] and out['feats_toy_maxdiff'] < 1e-12
                         and out['feats_toy0_maxdiff'] < 1e-12 and out['gate_ll_eq_feat3'] < 1e-12 and all(out['ok_order_p%d' % k] for k in POINTS)
                         and all(out['outer_refit_maxdiff_p%d' % k] < 1e-6 for k in POINTS))
    print(json.dumps(out, indent=1, default=float))
    jsave(out, 'selftest.json')
    if not out['all_ok']:
        sys.exit('SELFTEST FAILED')


# ------------------------------------------------------------------------------------------------ bowling data
def bowling_rows(k):
    return json.load(open(DATA + '/sys/belief3/features_A0_p%d.json' % k))['rows']


def crossfit_values(rows, folds_out=True):
    import egb as E
    cv = copy.deepcopy(rows)
    for r in cv:
        for key in ('p_star', 'pf_star', 'p_platt', 'pf_platt'):
            r.pop(key, None)
    E.crossfit(cv)
    outer = {(r['scene'], int(r['object'])): r['p_star'] for r in cv}
    nested = {}
    for j in range(5):
        sub = [copy.deepcopy(r) for r in rows if int(r['fold']) != j]
        for r in sub:
            for key in ('p_star', 'pf_star', 'p_platt', 'pf_platt'):
                r.pop(key, None)
        E.crossfit(sub)
        nested[j] = {(r['scene'], int(r['object'])): r['p_star'] for r in sub}
    return outer, nested


def stage_prep_bowling():
    import egb as E
    assert E.DEV_RUNS == B + '/deps/stage0_v3/ROLEFIX_T8', 'set BTS_DEV_RUNS'
    import night_e1_e2 as NE               # sets sys_belief_m.OO = devfix/oo (the golden path)
    SM = NE.SM
    out = {}
    for k in POINTS:
        t0 = time.time()
        R = SM.run_point(k)
        G6s = NE.build_g6(k)
        its = E.items_for(k)
        rows = bowling_rows(k)
        outer, nested = crossfit_values(rows)
        mx = max(abs(outer[(r['scene'], int(r['object']))] - r['p_star']) for r in rows)
        D = {}
        nbad = 0
        for s in sorted(R):
            r = R[s]
            rs = [x for x in rows if x['scene'] == s]
            assert [int(x['object']) for x in rs] == r['objs']
            truth = dict(np.load(its[s]['sealed']))
            cols = [int(x['col']) for x in rs]
            N0 = len(r['w'])
            Pt = truth['turn_position'][cols]
            disp = np.linalg.norm(r['d0P'][:N0][:, cols] - Pt[None], axis=-1)
            nbad += int(((disp > MOVE) & ~r['M']).sum())
            D[s] = dict(item=r['item'], objs=r['objs'], M=r['M'], w=r['w'], y=r['y'], sel=r['sel'], vis=r['vis'],
                        g=np.array([float(x['p_star']) for x in rs]), fold=int(rs[0]['fold']), fleft=float(rs[0]['f']),
                        disp=disp, G6=G6s[s][0], DSM=r['D'][('SYS-M', 4)])
            assert all(float(x['f']) == D[s]['fleft'] for x in rs)
        out[k] = dict(D=D, rows=rows, nested=nested, max_abs_outer_refit=mx, n_disp_gt_2cm_not_moved=nbad)
        print('prep +%d: %d recordings, refit outer p* max |diff| %.3g, disp>2cm & not moved %d, %.0fs' % (k, len(D), mx, nbad, time.time() - t0), flush=True)
    psave(out, 'bowling.pkl')


def bowling_arms(D, k):
    """per recording: groups, validity, base orders (S6, S3, JW, FSUP), features with outer g"""
    PP = P8()
    A = {}
    for s, d in D.items():
        M, w, g, vis = d['M'], d['w'], d['g'], d['vis']
        und = ~vis
        G = PP.groups(M, w)
        valid = np.array([bool(M[m[0]][vis].all()) for m in G])
        og, _ = PP.order_g(G, M, w, g, und, vis, 1)
        ow = PP.order_w(G, w)
        cols = d['sel'] & und
        X = feats(G, M, w, g, und, d['disp'], d['fleft'])
        truthg = np.array([bool((M[m[0]][cols] == d['y'][cols]).all()) for m in G]) if cols.any() else np.zeros(len(G), bool)
        A[s] = dict(G=G, valid=valid, og=og, ow=ow, cols=cols, X=X, truthg=truthg, und=und)
    return A


def arm_rows(D, A, orders, K=4):
    """orders: s -> (Glist, order). returns per-recording hit array and future-1 counts"""
    recs = sorted(D)
    h = np.zeros(len(recs)); X1 = np.zeros((len(recs), 4))
    for i, s in enumerate(recs):
        d = D[s]; Gl, o = orders[s]
        idx, _ = P8().take(Gl, o, K)
        h[i] = hit(d['M'], idx, d['y'], A[s]['cols'])
        c = A[s]['cols']; y = d['y']; m1 = d['M'][idx[0]]
        X1[i] = [m1[c & y].sum(), (c & y).sum(), m1[c & ~y].sum(), (c & ~y).sum()]
    return h, X1


def stage_gate0():
    import sys_belief2 as S2
    Bw = pload('bowling.pkl')
    res = {}
    PP = P8()
    for k in POINTS:
        D = Bw[k]['D']; recs = sorted(D)
        A = bowling_arms(D, k)
        # golden (night_e1_e2 definitions: all scored objects)
        cov_all = np.array([float((D[s]['M'][D[s]['DSM']][:, D[s]['sel']] == D[s]['y'][D[s]['sel']][None]).all(1).any()) for s in recs])
        ub = np.array([float(((D[s]['M'][:, D[s]['sel']] != D[s]['y'][D[s]['sel']][None]).sum(1) == 0).any()) for s in recs])
        take_eq = sum(int(np.array_equal(PP.take(D[s]['G6'], range(len(D[s]['G6'])), 4)[0], D[s]['DSM'])) for s in recs)
        ok = abs(cov_all.mean() - GOLD[k]['cov4']) < 5e-5 and abs(ub.mean() - GOLD[k]['ub']) < 5e-5 and take_eq == len(recs)
        S6h, S6x = arm_rows(D, A, {s: (D[s]['G6'], range(len(D[s]['G6']))) for s in recs})
        S3h, S3x = arm_rows(D, A, {s: (A[s]['G'], A[s]['og']) for s in recs})
        S3all = np.array([float((D[s]['M'][PP.take(A[s]['G'], A[s]['og'], 4)[0]][:, D[s]['sel']] == D[s]['y'][D[s]['sel']][None]).all(1).any()) for s in recs])
        nu0 = sum(int(not A[s]['cols'].any()) for s in recs)
        npins = int(sum(A[s]['cols'].sum() for s in recs)); nmov = int(sum((A[s]['cols'] & D[s]['y']).sum() for s in recs))
        dev = set()
        for f in range(5):
            dev |= {l.strip().split('/')[-1] for l in open(OO + '/devfix/recordings_fold%d.txt' % f) if l.strip()}
        ids_ok = len(dev) == 126 and len(recs) == 126 and all(s.split('__')[-1].split('/')[-1] in dev for s in recs)
        ok = ok and ids_ok and (k != 0 or (npins, nmov) == GOLD_PINS0) and abs(S6h.mean() - BASE_FIXED[k]) < 5e-5
        print('  pins not seen moving (scored) %d, moved %d%s; ids in devfix folds: %s; S6 primary vs BASE %.4f' % (
            npins, nmov, ' (golden %d / %d)' % GOLD_PINS0 if k == 0 else '', ids_ok, BASE_FIXED[k]), flush=True)
        res[k] = dict(n_pins_not_seen_moving=npins, n_moved_not_seen_moving=nmov, ids_in_devfix=bool(ids_ok), cov4_S6_alldef=cov_all.mean(), ub_alldef=ub.mean(), take_eq=take_eq, n=len(recs), golden_ok=bool(ok),
                      S6_primary=S6h.mean(), S3_primary=S3h.mean(), S3_alldef=S3all.mean(), nu0=nu0,
                      S6_d1=float(S2.agg(S6x, None)[2]), S3_d1=float(S2.agg(S3x, None)[2]))
        print('GATE0 +%d: S6 cov4 (night def) %.4f target %.4f | particles %.4f target %.4f | take==stored %d/%d -> %s' % (
            k, cov_all.mean(), GOLD[k]['cov4'], ub.mean(), GOLD[k]['ub'], take_eq, len(recs), 'OK' if ok else 'MISMATCH'), flush=True)
        print('  primary def (not seen moving): S6 %.4f  S3 %.4f (S3 night def %.4f); nu=0 recordings %d' % (S6h.mean(), S3h.mean(), S3all.mean(), nu0), flush=True)
    jsave(res, 'gate0.json')
    if not all(res[k]['golden_ok'] for k in POINTS):
        sys.exit('GATE 0 MISMATCH: VOID, stop')


# ------------------------------------------------------------------------------------------------ ranker on bowling
def train_set(D, A, recs, gvals, cols=None, perm_rng=None):
    """candidate features (valid groups only) and labels for the given training recordings; gvals: s -> gate values"""
    Xs, labs = [], []
    for s in recs:
        a = A[s]; d = D[s]
        if not a['cols'].any():
            continue
        v = a['valid'] if a['valid'].any() else np.ones_like(a['valid'])
        lab = a['truthg'] & v
        if not lab.any():
            continue
        X = a['X'].copy()
        X[:, 2] = gate_ll(a['G'], d['M'], gvals[s], a['und'])
        X = X[v]; lab = lab[v]
        if perm_rng is not None:
            lab = np.zeros(len(X), bool); lab[perm_rng.integers(len(X))] = True
        Xs.append(X); labs.append(lab)
    return Xs, labs


def g_nested(D, nested, j):
    return {s: np.array([nested[j][(s, o)] for o in D[s]['objs']]) for s in D if D[s]['fold'] != j}


def crossfit_orders(D, A, nested, cols=None, perm_rng=None, outer=None):
    """held-out scores per recording from models fitted on the other 4 folds (nested gate values in training)"""
    sc = {}
    models = {}
    for j in range(5):
        tr = sorted(s for s in D if D[s]['fold'] != j)
        Xs, labs = train_set(D, A, tr, g_nested(D, nested, j), cols, perm_rng)
        m = Ranker(cols).fit(Xs, labs)
        models[j] = m
        for s in D:
            if D[s]['fold'] == j:
                X = A[s]['X'] if outer is None else _with_g(A[s], D[s], outer[s])
                sc[s] = m.score(X)
    return sc, models


def _with_g(a, d, g):
    X = a['X'].copy(); X[:, 2] = gate_ll(a['G'], d['M'], g, a['und']); return X


def orders_from(A, D, sc):
    return {s: (A[s]['G'], order_by(A[s]['G'], D[s]['w'], sc[s], A[s]['valid'])) for s in A}


def stage_gate2():
    Bw = pload('bowling.pkl'); g0 = json.load(open(SCR + '/gate0.json'))
    bars = open(OO + '/probes/k1b/BARS_k1b.md').read()
    assert 'BASE = S6' in bars, 'BASE not in BARS_k1b.md'
    assert all(g0[str(k)]['golden_ok'] for k in POINTS), 'Gate 0 not passed'
    assert os.path.exists(SCR + '/selftest.json') and json.load(open(SCR + '/selftest.json'))['all_ok'], 'selftest not passed'
    res = {}
    for k in POINTS:
        D = Bw[k]['D']; A = bowling_arms(D, k); recs = sorted(D)
        Xs, labs = train_set(D, A, recs, {s: D[s]['g'] for s in recs})
        m = Ranker().fit(Xs, labs)
        sc = {s: m.score(A[s]['X']) for s in recs}
        h, _ = arm_rows(D, A, orders_from(A, D, sc))
        base = BASE_FIXED[k]; assert abs(g0[str(k)]['S6_primary'] - base) < 5e-5
        res[k] = dict(insample=h.mean(), BASE=base, S3=g0[str(k)]['S3_primary'], diff_BASE=h.mean() - base, diff_S3=h.mean() - g0[str(k)]['S3_primary'],
                      n_train=len(Xs), beta=m.b.tolist())
        print('GATE2 +%d: in-sample ranker cov4 %.4f, BASE %.4f (diff %+.4f), S3 %.4f (diff %+.4f), training recordings %d' % (
            k, h.mean(), base, h.mean() - base, g0[str(k)]['S3_primary'], h.mean() - g0[str(k)]['S3_primary'], len(Xs)), flush=True)
    res['verdict'] = 'PASS' if res[0]['diff_BASE'] >= .08 else 'STOP (in-sample gain over BASE < +.08 at +0)'
    print('GATE2 verdict:', res['verdict'])
    jsave(res, 'gate2.json')
    if res[0]['diff_BASE'] < .08:
        sys.exit('GATE 2 STOP (no main stage; run: table)')


def stage_main(pts=POINTS):
    import sys_belief2 as S2
    g2 = json.load(open(SCR + '/gate2.json'))
    assert g2['verdict'] == 'PASS', 'Gate 2 stopped: main not run (BARS_k1b B3)'
    Bw = pload('bowling.pkl'); g0 = json.load(open(SCR + '/gate0.json'))
    res = json.load(open(SCR + '/main.json')) if os.path.exists(SCR + '/main.json') else {}
    res = {int(a) if a.isdigit() else a: b for a, b in res.items()}
    for k in pts:
        t0 = time.time()
        D = Bw[k]['D']; nested = Bw[k]['nested']; A = bowling_arms(D, k); recs = sorted(D); n = len(recs)
        bi = bidx(n)
        H, X1 = {}, {}
        sc, models = crossfit_orders(D, A, nested)
        H['RANKER'], X1['RANKER'] = arm_rows(D, A, orders_from(A, D, sc))
        scc, _ = crossfit_orders(D, A, nested, cols=list(CTRL))
        H['CONTROL_i'], X1['CONTROL_i'] = arm_rows(D, A, orders_from(A, D, scc))
        H['S6'], X1['S6'] = arm_rows(D, A, {s: (D[s]['G6'], range(len(D[s]['G6']))) for s in recs})
        H['S3'], X1['S3'] = arm_rows(D, A, {s: (A[s]['G'], A[s]['og']) for s in recs})
        H['JW'], X1['JW'] = arm_rows(D, A, {s: (A[s]['G'], A[s]['ow']) for s in recs})
        H['FSUP'], X1['FSUP'] = arm_rows(D, A, {s: (A[s]['G'], order_by(A[s]['G'], D[s]['w'], A[s]['X'][:, 2], A[s]['valid'])) for s in recs})
        assert abs(H['S6'].mean() - g0[str(k)]['S6_primary']) < 1e-12 and abs(H['S3'].mean() - g0[str(k)]['S3_primary']) < 1e-12
        base_name = 'S6'                      # BARS_k1b: BASE = S6 (fixed before computing)
        assert abs(H['S6'].mean() - BASE_FIXED[k]) < 5e-5
        r = dict(n=n, base_name=base_name, arms={}, diffs={})
        for a_, h in H.items():
            l_, h_ = ci(h[bi].mean(1))
            d1 = S2.agg(X1[a_], None)
            d1b = S2.agg(X1[a_], bi)[:, 2]
            r['arms'][a_] = dict(cov4=h.mean(), lo=l_, hi=h_, fut1_H=float(d1[0]), fut1_F=float(d1[1]), fut1_d=float(d1[2]),
                                 fut1_d_lo=ci(d1b)[0], fut1_d_hi=ci(d1b)[1])
        for a_, b_ in (('RANKER', base_name), ('RANKER', 'CONTROL_i'), ('RANKER', 'S6'), ('RANKER', 'S3'), ('RANKER', 'JW'), ('RANKER', 'FSUP'),
                       ('CONTROL_i', base_name)):
            dv = H[a_] - H[b_]; l_, h_ = ci(dv[bi].mean(1))
            r['diffs']['%s-%s' % (a_, b_)] = dict(v=dv.mean(), lo=l_, hi=h_)
        dd = S2.agg(X1['RANKER'], bi)[:, 2] - S2.agg(X1['S6'], bi)[:, 2]
        r['diffs']['fut1_d RANKER-S6'] = dict(v=r['arms']['RANKER']['fut1_d'] - r['arms']['S6']['fut1_d'], lo=ci(dd)[0], hi=ci(dd)[1])
        r['beta_fold'] = {j: dict(zip(FEATS, m.b.tolist())) for j, m in models.items()}
        # leak test: permute y of fold-0 rows, redo gate cross-fit, nested values, labels, fold-0 model
        rows = copy.deepcopy(Bw[k]['rows'])
        i0 = [i for i, x in enumerate(rows) if int(x['fold']) == 0]
        pv = np.random.default_rng(0).permutation([rows[i]['y'] for i in i0])
        for i, v in zip(i0, pv):
            rows[i]['y'] = v
        outer_p, nested_p = crossfit_values(rows)
        outer_0, _ = crossfit_values(Bw[k]['rows'])
        Dq = copy.deepcopy(D)
        for s in Dq:
            Dq[s]['g'] = np.array([outer_0[(s, o)] for o in Dq[s]['objs']])
        sc0, _ = crossfit_orders(Dq, bowling_arms(Dq, k), nested)
        Dp = copy.deepcopy(D)
        yrow = {(x['scene'], int(x['object'])): bool(x['y']) for x in rows}
        for s in Dp:
            Dp[s]['y'] = np.array([yrow[(s, o)] for o in Dp[s]['objs']])
            Dp[s]['g'] = np.array([outer_p[(s, o)] for o in Dp[s]['objs']])
        Ap = bowling_arms(Dp, k)
        scp, _ = crossfit_orders(Dp, Ap, nested_p)
        f0 = [s for s in recs if D[s]['fold'] == 0]
        leak = max(float(np.abs(scp[s] - sc0[s]).max()) for s in f0)
        r['leak_max_abs_score_change_fold0'] = leak
        r['leak_unchanged'] = bool(leak < 1e-9)
        # positive control (BARS_k1b B2): outer p* (fitted WITH fold 0) as training gate values -> fold-0 scores should move
        sc0c, _ = crossfit_orders(Dq, bowling_arms(Dq, k), {j: outer_0 for j in range(5)})
        scpc, _ = crossfit_orders(Dp, Ap, {j: outer_p for j in range(5)})
        r['leak_positive_control_max_change'] = max(float(np.abs(scpc[s] - sc0c[s]).max()) for s in f0)
        print('   leak test: nested max change %.3g (must be < 1e-9); positive control (outer p*) %.3g (should be > 0)' % (
            leak, r['leak_positive_control_max_change']), flush=True)
        # permutation null (within-recording labels), 200
        rng = np.random.default_rng(0)
        null = []
        for p_ in range(NPERM):
            scn, _ = crossfit_orders(D, A, nested, perm_rng=rng)
            null.append(arm_rows(D, A, orders_from(A, D, scn))[0].mean())
        null = np.array(null)
        r['perm_null'] = dict(mean=null.mean(), p95=float(np.percentile(null, 95)), max=null.max(),
                              p_value=float((1 + (null >= H['RANKER'].mean()).sum()) / (1 + NPERM)))
        r['per_recording'] = {a_: H[a_].tolist() for a_ in H}
        res[k] = r
        print('MAIN +%d (%.0fs): ' % (k, time.time() - t0) + '  '.join('%s %.4f' % (a_, H[a_].mean()) for a_ in H), flush=True)
        for nm, dv in r['diffs'].items():
            print('   %s %+.4f [%+.4f, %+.4f]' % (nm, dv['v'], dv['lo'], dv['hi']))
        print('   fut1 d\': ' + '  '.join('%s %.3f' % (a_, r['arms'][a_]['fut1_d']) for a_ in H))
        print('   leak max change %.3g; perm null mean %.4f p95 %.4f' % (leak, null.mean(), r['perm_null']['p95']), flush=True)
        jsave(res, 'main.json')
    if 0 not in res:
        return
    # verdict at the primary cell (+0)
    r = res[0]; R_ = r['arms']['RANKER']['cov4']; base = r['arms'][r['base_name']]['cov4']
    dB = r['diffs']['RANKER-%s' % r['base_name']]; dC = r['diffs']['RANKER-CONTROL_i']
    gain = R_ - base
    capture = (r['arms']['CONTROL_i']['cov4'] - base) / gain if gain > 0 else None
    jw, fs = r['arms']['JW']['cov4'], r['arms']['FSUP']['cov4']
    P = dict(gain_ge_06_ci_pos=bool(dB['v'] >= .06 and dB['lo'] > 0), ctrl_ci_pos=bool(dC['lo'] > 0), ge_max_jw_fsup=bool(R_ >= max(jw, fs)),
             fut1_d_ok=bool(r['arms']['RANKER']['fut1_d'] >= r['arms']['S6']['fut1_d'] - .10), null_le_base=bool(r['perm_null']['mean'] <= base),
             leak_ok=r['leak_unchanged'])
    Kc = dict(gain_lt_03_or_ci0=bool(dB['v'] < .03 or dB['lo'] <= 0), ctrl_captures_80=bool(capture is not None and capture >= .8),
              below_fsup_or_jw=bool(R_ < fs or R_ < jw))
    verdict = 'KILL' if any(Kc.values()) else ('PASS' if all(P.values()) else 'WEAK')
    res['verdict'] = dict(verdict=verdict, pass_conditions=P, kill_conditions=Kc, control_capture=capture, BASE=r['base_name'])
    print('VERDICT (primary cell bowling +0):', verdict, P, Kc, 'capture', capture)
    jsave(res, 'main.json')


def stage_table():
    out = []
    note = 'UNVERIFIED, EXPLORATORY, development only; paired recording bootstrap 10,000 default_rng(0)'
    def add(**kw):
        kw.setdefault('note', note); out.append(kw)
    g0 = json.load(open(SCR + '/gate0.json'))
    for k in ('0', '2'):
        x = g0[k]
        add(stage='gate0', point='+' + k, row='S6 cov4 night def (golden %.4f)' % GOLD[int(k)]['cov4'], value='%.4f' % x['cov4_S6_alldef'], lo='', hi='')
        add(stage='gate0', point='+' + k, row='particles hold truth night def (golden %.4f)' % GOLD[int(k)]['ub'], value='%.4f' % x['ub_alldef'], lo='', hi='')
        add(stage='gate0', point='+' + k, row='take(G6)==stored SYS-M K4', value='%d/%d' % (x['take_eq'], x['n']), lo='', hi='')
        add(stage='gate0', point='+' + k, row='scored pins not seen moving / of which moved' + (' (golden 1007 / 399)' if k == '0' else ''),
            value='%d / %d' % (x['n_pins_not_seen_moving'], x['n_moved_not_seen_moving']), lo='', hi='')
        add(stage='gate0', point='+' + k, row='S6 future-1 d\' (not seen moving)', value='%.4f' % x['S6_d1'], lo='', hi='')
        add(stage='gate0', point='+' + k, row='S6 cov4 primary def', value='%.4f' % x['S6_primary'], lo='', hi='')
        add(stage='gate0', point='+' + k, row='S3 cov4 primary def (no golden)', value='%.4f' % x['S3_primary'], lo='', hi='')
        add(stage='gate0', point='+' + k, row='S3 cov4 night def (pre-fix .349/.532 context)', value='%.4f' % x['S3_alldef'], lo='', hi='')
    if os.path.exists(SCR + '/gate2.json'):
        g2 = json.load(open(SCR + '/gate2.json'))
        for k in ('0', '2'):
            add(stage='gate2', point='+' + k, row='in-sample ranker cov4', value='%.4f' % g2[k]['insample'], lo='', hi='')
            add(stage='gate2', point='+' + k, row='in-sample ranker - BASE', value='%+.4f' % g2[k]['diff_BASE'], lo='', hi='')
        add(stage='gate2', point='+0', row='verdict', value=g2['verdict'], lo='', hi='')
    if os.path.exists(SCR + '/main.json'):
        mj = json.load(open(SCR + '/main.json'))
        for k in ('0', '2'):
            r = mj[k]
            for a_, v in r['arms'].items():
                add(stage='main', point='+' + k, row='%s cov4' % a_, value='%.4f' % v['cov4'], lo='%.4f' % v['lo'], hi='%.4f' % v['hi'])
                add(stage='main', point='+' + k, row='%s future-1 d\' (not seen moving)' % a_, value='%.4f' % v['fut1_d'], lo='%.4f' % v['fut1_d_lo'], hi='%.4f' % v['fut1_d_hi'])
            for nm, v in r['diffs'].items():
                add(stage='main', point='+' + k, row=nm, value='%+.4f' % v['v'], lo='%+.4f' % v['lo'], hi='%+.4f' % v['hi'])
            add(stage='main', point='+' + k, row='BASE', value=r['base_name'], lo='', hi='')
            add(stage='main', point='+' + k, row='leak max |score change| fold 0', value='%.3g' % r['leak_max_abs_score_change_fold0'], lo='', hi='')
            add(stage='main', point='+' + k, row='leak positive control (outer p* in training) max |score change| fold 0', value='%.3g' % r['leak_positive_control_max_change'], lo='', hi='')
            add(stage='main', point='+' + k, row='permutation null p-value (ranker cov4 >= null)', value='%.4f' % r['perm_null']['p_value'], lo='', hi='')
            add(stage='main', point='+' + k, row='permutation null mean cov4 (200)', value='%.4f' % r['perm_null']['mean'], lo='', hi='%.4f' % r['perm_null']['p95'],
                note=note + '; hi = null 95th percentile')
        v = mj['verdict']
        add(stage='main', point='+0', row='VERDICT', value=v['verdict'], lo='', hi='', note=json.dumps(dict(P=v['pass_conditions'], K=v['kill_conditions'], capture=v['control_capture'])).replace(',', ';'))
    f = TOUT + '/k1b_ranker.csv'
    assert not os.path.exists(f), 'refuse to overwrite ' + f
    with open(f, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, ['stage', 'point', 'row', 'value', 'lo', 'hi', 'note']); wr.writeheader(); wr.writerows(out)
    print('wrote', f, len(out))


if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'main' and len(sys.argv) > 2:
        stage_main((int(sys.argv[2]),)); sys.exit()
    dict({'prep-bowling': stage_prep_bowling, 'gate0': stage_gate0, 'selftest': stage_selftest,
          'gate2': stage_gate2, 'main': stage_main, 'table': stage_table})[st]()
