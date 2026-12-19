"""CARD K1 (oov2/DIRECTIONS_1218.md, decision.md C73): outcome ranker over the particles, with the cube support gate first.
EXPLORATORY, development recordings only, CPU, one process, stored files only; nothing re-simulated. Every number UNVERIFIED.
Bars and readings: probes/k1/BARS_k1.md (written before computing). Stages, one invocation each, in this order:
    prep-bowling | gate0 | prep-cube | gate1 | gate2 | main | cube | table
    PYTHONPATH= OMP_NUM_THREADS=2 BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8 $B/env/rfr/bin/python code/k1_ranker.py <stage>
Intermediate results go to the session scratchpad (K1_SCR); new files written: tables/k1_cube_support.csv (gate1),
tables/k1_ranker.csv (table). Refuses to overwrite.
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
SCR = os.environ.get('K1_SCR', '/tmp/claude-115815/s/063536345239/scratchpad/k1')
TOUT = os.environ.get('K1_TABLES', OO + '/tables')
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
        res[k] = dict(cov4_S6_alldef=cov_all.mean(), ub_alldef=ub.mean(), take_eq=take_eq, n=len(recs), golden_ok=bool(ok),
                      S6_primary=S6h.mean(), S3_primary=S3h.mean(), S3_alldef=S3all.mean(), nu0=nu0,
                      S6_d1=float(S2.agg(S6x, None)[2]), S3_d1=float(S2.agg(S3x, None)[2]))
        print('GATE0 +%d: S6 cov4 (night def) %.4f target %.4f | particles %.4f target %.4f | take==stored %d/%d -> %s' % (
            k, cov_all.mean(), GOLD[k]['cov4'], ub.mean(), GOLD[k]['ub'], take_eq, len(recs), 'OK' if ok else 'MISMATCH'), flush=True)
        print('  primary def (not seen moving): S6 %.4f  S3 %.4f (S3 night def %.4f); nu=0 recordings %d' % (S6h.mean(), S3h.mean(), S3all.mean(), nu0), flush=True)
    jsave(res, 'gate0.json')
    if not all(res[k]['golden_ok'] for k in POINTS):
        sys.exit('GATE 0 MISMATCH: VOID, stop')


# ------------------------------------------------------------------------------------------------ cubes
def cube_ids(k):
    lines = [l.strip() for l in open(OO + '/cube/split_dev.txt') if l.strip()]
    import cube2_belief as CB
    return [s for s in lines if os.path.exists('%s/cube/port2/teacher/p%d/%s.npz' % (OO, k, CB.item_name(s, k)))]


def stage_prep_cube():
    import cube2_lib as CL
    import cube2_belief as CB
    import egb as E
    out = {}
    for k in POINTS:
        t0 = time.time()
        ids = cube_ids(k)
        Fk = json.load(open(OO + '/cube/port2/gate_transfer.json'))['points'][str(k)]
        cf = Fk['coefs']
        st = json.load(open(OO + '/cube/port2/belief/TRANSFER/state_p%d.json' % k))['pins']
        pins = {(r['scene'], int(r['object'])): r for r in json.load(open(OO + '/cube/pins_p%d.json' % k))}
        fo = {}
        for (s, o), r in pins.items():
            fo.setdefault(s, int(r['fold']))
        fo2 = CL.folds()
        D = {}; maxg = 0.0; nfb = 0; nsplit_bad = 0; nbad = 0
        for s in ids:
            g = CL.look(s, k); T = CB.turn_view(g)
            fc = np.load('%s/cube/port2/teacher/p%d/%s.npz' % (OO, k, CB.item_name(s, k)))
            if s not in fo:
                nfb += 1
            fold = fo.get(s, fo2.get(s, -1))
            rows, M, w, P, Q = CB.pin_rows(g, T, fc, k, s, fold, g['frames_left'])
            gm = np.array([float(CB.sig(E.design([r], 'q')[0] @ np.array(cf['moved|' + r['s']]['w']))) for r in rows])
            for r, x in zip(rows, gm):
                q = '%s|%d' % (s, r['object'])
                if q in st:
                    maxg = max(maxg, abs(st[q]['g'][0] - x))
            vis = np.array([r['vis'] for r in rows])
            sel = np.array([(s, r['object']) in pins for r in rows])
            y = np.array([bool(pins[(s, r['object'])]['outcome']) if (s, r['object']) in pins else False for r in rows])
            for r, a in zip(rows, sel):
                if a:
                    nsplit_bad += int((pins[(s, r['object'])]['split'] == 'visible') != r['vis'])
            cols = [r['col'] for r in rows]
            disp = np.linalg.norm(np.asarray(P)[:, cols] - T['turn_position'][cols][None], axis=-1) if cols else np.zeros((len(w), 0))
            nbad += int(((disp > MOVE) & ~M).sum())
            D[s] = dict(item=CB.item_name(s, k), objs=[r['object'] for r in rows], M=M, w=w, y=y, sel=sel, vis=vis, g=gm, fold=fold,
                        fleft=float(g['frames_left']), disp=disp)
        out[k] = dict(D=D, max_abs_g_vs_state=maxg, fold_fallback=nfb, split_mismatch=nsplit_bad, n_disp_gt_2cm_not_moved=nbad)
        print('cube prep +%d: %d recordings (split_dev lines with teacher npz), max |g - state g| %.3g, fold fallback %d, split mismatches %d, %.0fs'
              % (k, len(D), maxg, nfb, nsplit_bad, time.time() - t0), flush=True)
        assert nsplit_bad == 0
    psave(out, 'cube.pkl')


def chance_B(Msel, y, und_s, p, n_out, rngB):
    nu = int(und_s.sum())
    if nu == 0:
        return 1.0
    codes = np.arange(2 ** nu)
    bits = ((codes[:, None] >> np.arange(nu)[None]) & 1).astype(bool)
    pr = np.prod(np.where(bits, p, 1 - p), 1); pr = pr / pr.sum()
    tcode = int((y[und_s].astype(int) << np.arange(nu)).sum())
    m = min(n_out, 2 ** nu)
    if m >= 2 ** nu:
        return 1.0
    return float(np.mean([tcode in rngB.choice(2 ** nu, size=m, replace=False, p=pr) for _ in range(NSET)]))


def stage_gate1():
    PP = P8()
    Cb = pload('cube.pkl')
    rngB = np.random.default_rng(0)
    res, rows_out = {}, []
    for k in POINTS:
        D = Cb[k]['D']; recs = sorted(D); n = len(recs)
        und_y = {s: D[s]['y'][D[s]['sel'] & ~D[s]['vis']] for s in recs}
        pbase = {f: float(np.concatenate([und_y[s] for s in recs if D[s]['fold'] != f]).mean()) for f in sorted({D[s]['fold'] for s in recs})}
        hold, hold_all, cB, cBr, nout, s3_4, s3_16, nu0 = (np.zeros(n) for _ in range(8))
        for i, s in enumerate(recs):
            d = D[s]; M, w, y, sel, vis = d['M'], d['w'], d['y'], d['sel'], d['vis']
            und = ~vis; cols = sel & und
            Ms = M[:, sel]; ys = y[sel]; und_s = ~vis[sel]
            nu0[i] = float(not cols.any())
            hold[i] = 1.0 if not cols.any() else float((M[:, cols] == y[cols][None]).all(1).any())
            hold_all[i] = float((Ms == ys[None]).all(1).any()) if sel.any() else 1.0
            n_o = len({x.tobytes() for x in Ms}) if sel.any() else 1
            n_r = len({x.tobytes() for x in M[:, cols]}) if cols.any() else 1
            nout[i] = n_o
            cB[i] = chance_B(Ms, ys, und_s, pbase[d['fold']], n_o, rngB)
            G = PP.groups(M, w)
            og, _ = PP.order_g(G, M, w, d['g'], und, vis, 1)
            s3_4[i] = hit(M, PP.take(G, og, 4)[0], y, cols)
            s3_16[i] = hit(M, PP.take(G, og, 16)[0], y, cols)
            D[s]['_n_r'] = n_r
        rngR = np.random.default_rng(1)
        for i, s in enumerate(recs):
            d = D[s]; sel, vis = d['sel'], d['vis']
            cBr[i] = chance_B(None, d['y'][sel], ~vis[sel], pbase[d['fold']], d['_n_r'], rngR)
        bi = bidx(n)
        gap = hold - cB
        lo, hi = ci(gap[bi].mean(1))
        res[k] = dict(n=n, hold=hold.mean(), hold_alldef=hold_all.mean(), chanceB=cB.mean(), chanceB_restricted_nongating=cBr.mean(),
                      gap=gap.mean(), gap_lo=lo, gap_hi=hi, S3_cov4=s3_4.mean(), S3_cov16=s3_16.mean(), n_out_mean=nout.mean(),
                      nu0=int(nu0.sum()), base_rates=pbase, gap_below_15=bool(gap.mean() < .15))
        for nm, v in (('particles_hold_truth (not seen moving)', hold), ('particles_hold_truth (all scored, non-gating)', hold_all),
                      ('chance_B (E1 rule, gating)', cB), ('chance_B restricted n_out (non-gating)', cBr), ('particles minus chance_B', gap),
                      ('S3 coverage@4 (transferred gate)', s3_4), ('S3 coverage@16 (transferred gate)', s3_16), ('n_out', nout),
                      ('recordings with no scored not-seen-moving cube', nu0)):
            l_, h_ = ci(v[bi].mean(1))
            rows_out.append(dict(scene_type='cube_stacks', point='+%d' % k, quantity=nm, value='%.4f' % v.mean(), lo='%.4f' % l_, hi='%.4f' % h_,
                                 n_recordings=n, note='UNVERIFIED, EXPLORATORY, development; paired recording bootstrap 10,000 default_rng(0)'))
        print('GATE1 +%d: n %d  hold %.4f  chanceB %.4f  gap %.4f [%.4f, %.4f]  S3@4 %.4f  S3@16 %.4f  (restricted chanceB %.4f, hold all-scored %.4f, nu0 %d)'
              % (k, n, hold.mean(), cB.mean(), gap.mean(), lo, hi, s3_4.mean(), s3_16.mean(), cBr.mean(), hold_all.mean(), int(nu0.sum())), flush=True)
    both = res[0]['gap_below_15'] and res[2]['gap_below_15']
    verdict = 'KILL two-scene story (gap < .15 at both points): STOP' if both else (
        'cube half at +2 only (gap < .15 at +0 only)' if res[0]['gap_below_15'] else 'PASS (cube half at both points)' if not res[2]['gap_below_15']
        else 'gap < .15 at +2 only: card silent; cube half runs at both points as written')
    for k in POINTS:
        res[k]['verdict'] = verdict
    rows_out.append(dict(scene_type='cube_stacks', point='both', quantity='GATE 1 verdict', value=verdict, lo='', hi='', n_recordings='', note='card K1 rule'))
    print('GATE1 verdict:', verdict)
    jsave(res, 'gate1.json')
    f = TOUT + '/k1_cube_support.csv'
    assert not os.path.exists(f), 'refuse to overwrite ' + f
    with open(f, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows_out[0].keys())); wr.writeheader(); wr.writerows(rows_out)
    print('wrote', f)
    if both:
        sys.exit('GATE 1 KILL: stop')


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
    bars = open(OO + '/probes/k1/BARS_k1.md').read()
    assert 'BASE =' in bars.split('## BASE')[-1], 'BASE not yet written into BARS_k1.md'
    res = {}
    for k in POINTS:
        D = Bw[k]['D']; A = bowling_arms(D, k); recs = sorted(D)
        Xs, labs = train_set(D, A, recs, {s: D[s]['g'] for s in recs})
        m = Ranker().fit(Xs, labs)
        sc = {s: m.score(A[s]['X']) for s in recs}
        h, _ = arm_rows(D, A, orders_from(A, D, sc))
        base = max(g0[str(k)]['S6_primary'], g0[str(k)]['S3_primary'])
        res[k] = dict(insample=h.mean(), BASE=base, S3=g0[str(k)]['S3_primary'], diff_BASE=h.mean() - base, diff_S3=h.mean() - g0[str(k)]['S3_primary'],
                      n_train=len(Xs), beta=m.b.tolist())
        print('GATE2 +%d: in-sample ranker cov4 %.4f, BASE %.4f (diff %+.4f), S3 %.4f (diff %+.4f), training recordings %d' % (
            k, h.mean(), base, h.mean() - base, g0[str(k)]['S3_primary'], h.mean() - g0[str(k)]['S3_primary'], len(Xs)), flush=True)
    res['verdict'] = 'PASS' if res[0]['diff_BASE'] >= .08 else 'STOP (in-sample gain over BASE < +.08 at +0)'
    print('GATE2 verdict:', res['verdict'])
    jsave(res, 'gate2.json')
    if res[0]['diff_BASE'] < .08:
        sys.exit('GATE 2 STOP')


def stage_main(pts=POINTS):
    import sys_belief2 as S2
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
        base_name = 'S6' if g0[str(k)]['S6_primary'] >= g0[str(k)]['S3_primary'] else 'S3'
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


def stage_cube():
    Bw = pload('bowling.pkl'); Cb = pload('cube.pkl'); g1 = json.load(open(SCR + '/gate1.json'))
    PP = P8()
    res = {}
    pts = [k for k in POINTS if not (k == 0 and g1['0']['gap_below_15'])]
    for k in pts:
        D = Bw[k]['D']; A = bowling_arms(D, k); recs = sorted(D)
        Xs, labs = train_set(D, A, recs, {s: D[s]['g'] for s in recs})
        m = Ranker().fit(Xs, labs)
        Dc = Cb[k]['D']; rc = sorted(Dc); n = len(rc)
        Ac = bowling_arms(Dc, k)
        hR = arm_rows(Dc, Ac, orders_from(Ac, Dc, {s: m.score(Ac[s]['X']) for s in rc}))[0]
        h3 = arm_rows(Dc, Ac, {s: (Ac[s]['G'], Ac[s]['og']) for s in rc})[0]
        bi = bidx(n); dv = hR - h3
        res[k] = dict(n=n, ranker=hR.mean(), ranker_ci=ci(hR[bi].mean(1)), S3=h3.mean(), S3_ci=ci(h3[bi].mean(1)), diff=dv.mean(), diff_ci=ci(dv[bi].mean(1)))
        print('CUBE TRANSFER +%d: n %d ranker %.4f  S3 %.4f  diff %+.4f [%+.4f, %+.4f]' % (k, n, hR.mean(), h3.mean(), dv.mean(), *res[k]['diff_ci']), flush=True)
    jsave(res, 'cube_transfer.json')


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
        add(stage='gate0', point='+' + k, row='S6 cov4 primary def', value='%.4f' % x['S6_primary'], lo='', hi='')
        add(stage='gate0', point='+' + k, row='S3 cov4 primary def (no golden)', value='%.4f' % x['S3_primary'], lo='', hi='')
        add(stage='gate0', point='+' + k, row='S3 cov4 night def (pre-fix .349/.532 context)', value='%.4f' % x['S3_alldef'], lo='', hi='')
    if os.path.exists(SCR + '/gate1.json'):
        g1 = json.load(open(SCR + '/gate1.json'))
        for k in ('0', '2'):
            add(stage='gate1', point='+' + k, row='cube particles_hold_truth - chance_B', value='%.4f' % g1[k]['gap'], lo='%.4f' % g1[k]['gap_lo'], hi='%.4f' % g1[k]['gap_hi'])
        add(stage='gate1', point='both', row='verdict', value=g1['0']['verdict'], lo='', hi='')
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
            add(stage='main', point='+' + k, row='permutation null mean cov4 (200)', value='%.4f' % r['perm_null']['mean'], lo='', hi='%.4f' % r['perm_null']['p95'],
                note=note + '; hi = null 95th percentile')
        v = mj['verdict']
        add(stage='main', point='+0', row='VERDICT', value=v['verdict'], lo='', hi='', note=json.dumps(dict(P=v['pass_conditions'], K=v['kill_conditions'], capture=v['control_capture'])).replace(',', ';'))
    if os.path.exists(SCR + '/cube_transfer.json'):
        ct = json.load(open(SCR + '/cube_transfer.json'))
        for k, v in ct.items():
            add(stage='cube_transfer', point='+' + k, row='bowling-trained ranker cov4 on cubes', value='%.4f' % v['ranker'], lo='%.4f' % v['ranker_ci'][0], hi='%.4f' % v['ranker_ci'][1])
            add(stage='cube_transfer', point='+' + k, row='cube S3 cov4', value='%.4f' % v['S3'], lo='%.4f' % v['S3_ci'][0], hi='%.4f' % v['S3_ci'][1])
            add(stage='cube_transfer', point='+' + k, row='ranker - S3', value='%+.4f' % v['diff'], lo='%+.4f' % v['diff_ci'][0], hi='%+.4f' % v['diff_ci'][1])
    f = TOUT + '/k1_ranker.csv'
    assert not os.path.exists(f), 'refuse to overwrite ' + f
    with open(f, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, ['stage', 'point', 'row', 'value', 'lo', 'hi', 'note']); wr.writeheader(); wr.writerows(out)
    print('wrote', f, len(out))


if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'main' and len(sys.argv) > 2:
        stage_main((int(sys.argv[2]),)); sys.exit()
    dict({'prep-bowling': stage_prep_bowling, 'gate0': stage_gate0, 'prep-cube': stage_prep_cube, 'gate1': stage_gate1,
          'gate2': stage_gate2, 'main': stage_main, 'cube': stage_cube, 'table': stage_table})[st]()
