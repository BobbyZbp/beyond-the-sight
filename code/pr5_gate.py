"""PR5 probe (decision.md C22; card cards/PR5_probe_gate_headroom.md): gate headroom. PROBE, exploratory; the system's gate
is not changed. CPU only, 1-2 threads, TRAIN dev only; reads no TEST file; rewrites no existing file.
Choices fixed before running: methods/pr5_gate_headroom.md.
    python pr5_gate.py --point 0|2      -> sys_quick/pr5/p{k}.pkl (all candidate values, checks, leak, importance)
    python pr5_gate.py --table          -> tables/pr5_gate_headroom.csv + logs/method_variants.jsonl (one line per candidate)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse, copy, json, pickle, sys, time
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief as SB              # noqa: E402
import sys_belief2 as S2             # noqa: E402

H = E.H
OO = E.OO
OUT = OO + '/sys_quick/pr5'
TAUS = S2.TAUS
CUR_NAMES = ['logit_q', 'log_d', 'log1p_f']
G2_NAMES = CUR_NAMES + ['ball_speed', 'along', 'perp', 't_ca_minus_return', 'blocked', 'n_near', 'log_mean_disp', 'log_std_disp',
                        'share_neighbour_moves']
ROWS = ['CURRENT', 'G1', 'G2-logistic', 'G2-trees', 'G3']


# ------------------------------------------------------------------------------------------------- data
def g2_features(it, rs):
    """geometry of the observed ball path (seen file) + ensemble statistics (A0 members vs the turn pose, as q)"""
    g = dict(np.load(it['seen'])); truth = dict(np.load(it['sealed']))
    fc = np.load(it['A0'])
    P, Q = np.asarray(fc['position'], float), np.asarray(fc['quaternion'], float)
    w = np.asarray(fc['weight'], float); w = w / w.sum()
    Pt, Qt = truth['turn_position'], truth['turn_quaternion']
    K = len(truth['role'])
    role, rad = g['role'], g['radius']
    b = int(np.where(role == 1)[0][0])
    ok = np.where(g['valid'][:, b])[0]
    t = g['frames'][ok].astype(float)
    A = np.column_stack([np.ones(len(t)), t])
    coef, *_ = np.linalg.lstsq(A, g['position'][ok, b], rcond=None)
    v = coef[1]; sp = float(np.linalg.norm(v))
    bl = coef[0] + v * float(g['frames'][-1])
    u = v / sp if sp > 1e-12 else np.zeros(3)
    last = {k: E.last_valid(g, k)[0] for k in range(K)}
    pins = [k for k in range(K) if role[k] == 2 and last[k] is not None]
    geo = {}
    for k in pins:
        dv = last[k] - bl
        al = float(dv @ u); pe = float(np.linalg.norm(dv - al * u))
        geo[k] = (al, pe)
    mv = {}
    for k in range(K):
        if role[k] == 2 and truth['turn_valid'][k]:
            mv[k] = H.outcome(Pt[k][None], Qt[k][None], P[:, k], Q[:, k])[0] > 0
    ftr = float(g['frames_to_return'])
    out = []
    for r in rs:
        k = r['col']
        _, disp, _ = H.outcome(Pt[k][None], Qt[k][None], P[:, k], Q[:, k])
        md = float(w @ disp); sd = float(np.sqrt(max(w @ (disp - md) ** 2, 0.0)))
        if k in geo:
            al, pe = geo[k]
            tca = float(np.clip(al / sp - ftr, -100, 100)) if sp > 1e-12 else 100.0
            blk = float(any(0 < geo[j][0] < al and geo[j][1] < rad[j] + rad[b] for j in pins if j != k))
            nb = [j for j in pins if j != k and np.linalg.norm(last[j] - last[k]) < 4 * rad[k]]
        else:                                   # never happens in the dev set (checked in the log); neutral values
            al, pe, tca, blk, nb = 0.0, 1.0, 100.0, 0.0, []
        nbv = [j for j in nb if j in mv]
        snb = float(w @ np.any(np.column_stack([mv[j] for j in nbv]), 1)) if nbv else 0.0
        out.append([sp, al, pe, tca, blk, float(len(nb)), np.log(md + 1e-4), np.log(sd + 1e-4), snb])
    return np.array(out, float), int(sum(r['col'] not in geo for r in rs))


def load(point):
    os.makedirs(OUT, exist_ok=True)
    cache = OUT + '/data_p%d.pkl' % point
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    its, rows = E.features('A0', point)
    floor = H.d_floor()
    recs = {}
    Xg2 = []
    nmiss = 0
    for s in sorted({r['scene'] for r in rows}):
        rs = [r for r in rows if r['scene'] == s]
        d0 = C.prep_item(its[s], [dict(r, p_star=0.0, pf_star=0.0) for r in rs], 'A0')   # targets t unused here
        N0 = len(d0['w'])
        recs[s] = dict(item=d0['item'], M=d0['A'][:N0, :len(rs)] > 0.5, w=d0['w'], P=d0['P'][:N0], Q=d0['Q'][:N0],
                       objects=[r['object'] for r in rs], sealed=its[s]['sealed'])
        xg, nm = g2_features(its[s], rs); nmiss += nm
        Xg2.append(xg)
    order = []
    for s in sorted(recs):
        order += [r for r in rows if r['scene'] == s]
    rows = order
    Xg2 = np.concatenate(Xg2)
    q = np.clip(np.array([r['q'] for r in rows]), 1e-3, 1 - 1e-3)
    Xc = np.column_stack([np.log(q / (1 - q)), np.log([r['d'] for r in rows]), np.log1p([r['f'] for r in rows])])
    D = dict(point=point, rows=rows, recs=recs, Xc=Xc, Xg2=np.column_stack([Xc, Xg2]),
             y=np.array([r['y'] for r in rows], float), s=np.array([r['s'] == 'mover' for r in rows]),
             fold=np.array([r['fold'] for r in rows]), scene=np.array([r['scene'] for r in rows]), n_geo_missing=nmiss,
             set_hash=E.set_hash(its))
    pickle.dump(D, open(cache, 'wb'))
    return D


# ------------------------------------------------------------------------------------------------- candidates
class Logit:
    """per-s L2 logistic (E.fit_logit, L2 1e-3). std=False + current features = the system's gate (E.crossfit 'moved')."""
    def __init__(self, X, std):
        self.X, self.std = X, std

    def fit(self, D, tr, y):
        self.m = {}
        for sv in (False, True):
            i = tr[D['s'][tr] == sv]
            if not len(i):
                continue
            mu, sd = (self.X[i].mean(0), self.X[i].std(0) + 1e-12) if self.std else (0.0, 1.0)
            Z = np.column_stack([np.ones(len(i)), (self.X[i] - mu) / sd])
            self.m[sv] = (mu, sd, E.fit_logit(Z, y[i]))
        return self

    def predict(self, D, te, X=None):
        X = self.X if X is None else X
        p = np.full(len(te), np.nan)
        for sv, (mu, sd, w) in self.m.items():
            j = D['s'][te] == sv
            Z = np.column_stack([np.ones(j.sum()), (X[te][j] - mu) / sd])
            p[j] = 1 / (1 + np.exp(-(Z @ w)))
        return p


def logloss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class Trees:
    def __init__(self, X):
        self.X = X

    def _xs(self, D, X, i):
        return np.column_stack([X[i], D['s'][i].astype(float)])

    def _clf(self, n):
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.1, max_iter=n, early_stopping=False, random_state=0)

    def fit(self, D, tr, y):
        fo = D['fold'][tr]
        curves = []
        for i in sorted(set(fo)):
            a, b = tr[fo != i], tr[fo == i]
            c = self._clf(200).fit(self._xs(D, self.X, a), y[a])
            curves.append([logloss(p[:, 1], y[b]) for p in c.staged_predict_proba(self._xs(D, self.X, b))])
        self.n = int(np.argmin(np.mean(curves, 0))) + 1
        self.c = self._clf(self.n).fit(self._xs(D, self.X, tr), y[tr])
        return self

    def predict(self, D, te, X=None):
        return self.c.predict_proba(self._xs(D, self.X if X is None else X, te))[:, 1]


class SetModel:
    SEEDS = range(5)
    EPOCHS = 200

    def __init__(self, X):
        self.X = X

    def _pack(self, D, X, idx, mu, sd):
        import torch
        Xs = np.column_stack([(X - mu) / sd, D['s'].astype(float)])
        sc = D['scene'][idx]
        groups = [idx[sc == s] for s in sorted(set(sc))]
        n = max(len(g) for g in groups)
        T = np.zeros((len(groups), n, Xs.shape[1]), np.float32); Mk = np.zeros((len(groups), n), np.float32)
        Y = np.zeros((len(groups), n), np.float32); pos = np.full((len(groups), n), -1)
        for a, g in enumerate(groups):
            T[a, :len(g)] = Xs[g]; Mk[a, :len(g)] = 1; Y[a, :len(g)] = D['_y'][g]; pos[a, :len(g)] = g
        return torch.tensor(T), torch.tensor(Mk), torch.tensor(Y), pos

    @staticmethod
    def _net(F, seed):
        import torch
        torch.manual_seed(seed)
        nn = torch.nn
        phi = nn.Sequential(nn.Linear(F, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        head = nn.Linear(64, 1)
        return phi, head

    @staticmethod
    def _fwd(phi, head, T, Mk):
        import torch
        h = phi(T)
        c = (h * Mk[..., None]).sum(1) / Mk.sum(1, keepdim=True).clamp(min=1)
        return head(torch.cat([h, c[:, None].expand_as(h)], -1))[..., 0]

    def _train(self, tr_pack, seed, epochs, va_pack=None):
        import torch
        T, Mk, Y, _ = tr_pack
        phi, head = self._net(T.shape[-1], seed)
        opt = torch.optim.Adam(list(phi.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-3)
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        curve = []
        for _ in range(epochs):
            opt.zero_grad()
            loss = (bce(self._fwd(phi, head, T, Mk), Y, reduction='none') * Mk).sum() / Mk.sum()
            loss.backward(); opt.step()
            if va_pack is not None:
                with torch.no_grad():
                    Tv, Mv, Yv, _ = va_pack
                    curve.append(float((bce(self._fwd(phi, head, Tv, Mv), Yv, reduction='none') * Mv).sum() / Mv.sum()))
        return (phi, head), curve

    def fit(self, D, tr, y):
        import torch
        torch.set_num_threads(1)
        D['_y'] = y
        fo = D['fold'][tr]
        curves = []
        for i in sorted(set(fo)):
            a, b = tr[fo != i], tr[fo == i]
            mu, sd = self.X[a].mean(0), self.X[a].std(0) + 1e-12
            pa, pb = self._pack(D, self.X, a, mu, sd), self._pack(D, self.X, b, mu, sd)
            for seed in self.SEEDS:
                curves.append(self._train(pa, seed, self.EPOCHS, pb)[1])
        self.n = int(np.argmin(np.mean(curves, 0))) + 1
        self.mu, self.sd = self.X[tr].mean(0), self.X[tr].std(0) + 1e-12
        pt = self._pack(D, self.X, tr, self.mu, self.sd)
        self.nets = [self._train(pt, seed, self.n)[0] for seed in self.SEEDS]
        return self

    def predict(self, D, te, X=None):
        import torch
        D['_y'] = np.zeros(len(D['y']))
        T, Mk, _, pos = self._pack(D, self.X if X is None else X, te, self.mu, self.sd)
        with torch.no_grad():
            p = np.mean([torch.sigmoid(self._fwd(phi, head, T, Mk)).numpy() for phi, head in self.nets], 0)
        out = np.full(len(D['y']), np.nan)
        out[pos[pos >= 0]] = p[pos >= 0]
        return out[te]


def make(name, D):
    return {'CURRENT': lambda: Logit(D['Xc'], False), 'G1': lambda: Trees(D['Xc']), 'G2-logistic': lambda: Logit(D['Xg2'], True),
            'G2-trees': lambda: Trees(D['Xg2']), 'G3': lambda: SetModel(D['Xg2'])}[name]()


def crossfit(name, D, y):
    """outer values g (fit on the other 4 folds), nested values nest[j] (array, NaN on fold j), outer models, inner choices"""
    fo = D['fold']; n = len(y)
    g = np.full(n, np.nan); models = {}; choice = {}
    nest = {j: np.full(n, np.nan) for j in range(5)}
    for j in range(5):
        tr, te = np.where(fo != j)[0], np.where(fo == j)[0]
        m = make(name, D).fit(D, tr, y)
        g[te] = m.predict(D, te); models[j] = m; choice[j] = getattr(m, 'n', None)
        for i in range(5):
            if i == j:
                continue
            tr2, te2 = np.where((fo != j) & (fo != i))[0], np.where(fo == i)[0]
            nest[j][te2] = make(name, D).fit(D, tr2, y).predict(D, te2)
    return g, nest, models, choice


def youden(g, y, sel):
    vals = [(t,) + S2.rates(g[sel] >= t, y[sel]) for t in TAUS]
    return max(vals, key=lambda v: (v[1] - v[2], v[0]))[0]


def taus(D, nest, y):
    """tau_j: S2.choose 'SYS' on d = v | g over all pins of the training folds; thr_j: Youden on not-seen-moving pins"""
    v = D['s']; tau, thr = {}, {}
    for j in range(5):
        tr = D['fold'] != j
        vals = [(t,) + S2.rates((v | (nest[j] >= t))[tr], y[tr]) for t in TAUS]
        tau[j] = S2.choose(vals)[0]
        thr[j] = youden(nest[j], y, tr & ~v)
    return tau, thr


def sample(D, g, tau):
    """unchanged sampler: d = seen OR g >= tau_fold; K4 min-mismatch whole members, sys4 seed 0 by A0 weight"""
    out = {}
    for s, R in D['recs'].items():
        i = np.where(D['scene'] == s)[0]
        t = tau[int(D['fold'][i[0]])]
        dvec = (D['s'][i] | (g[i] >= t)).astype(int)
        mis = (R['M'] != dvec[None].astype(bool)).sum(1)
        at = np.where(mis == mis.min())[0]
        w = R['w'][at]
        idx = at[SB.sys4(np.ones(len(at)) if w.sum() <= 0 else w, SB.SEED, R['item'])]
        out[s] = dict(d=dvec, idx=idx)
    return out


def shares(D, smp, n):
    floor = H.d_floor()
    sh = {}
    for s, R in D['recs'].items():
        idx = smp[s]['idx']
        truth = dict(np.load(R['sealed']))
        fc = dict(position=R['P'][idx][:n], quaternion=R['Q'][idx][:n], weight=np.full(n, 1.0 / n))
        for r in H.score_item(fc, truth, floor):
            if r['role'] == 2:
                sh[(s, r['object'])] = r['p']
    return sh


def run_point(point):
    t0 = time.time()
    D = load(point)
    y = D['y']
    print('p%d pins %d recs %d geo-missing %d (%.0fs)' % (point, len(y), len(D['recs']), D['n_geo_missing'], time.time() - t0), flush=True)
    res = dict(point=point, keys=[(r['scene'], r['object']) for r in D['rows']], y=y, s=D['s'], fold=D['fold'], scene=D['scene'])
    # ---- reproduction of the current gate
    rows = copy.deepcopy(D['rows'])
    E.crossfit(rows)
    pst = np.array([r['p_star'] for r in rows])
    chk = {}
    Sd = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % point))
    m = {(r['scene'], r['object']): r['p_star'] for r in Sd['rows']}
    chk['max_vs_features_json'] = float(max(abs(m[k] - p) for k, p in zip(res['keys'], pst)))
    for name in ('CURRENT',) + tuple(ROWS[1:]):
        t1 = time.time()
        g, nest, models, choice = crossfit(name, D, y)
        tau, thr = taus(D, nest, y)
        smp = sample(D, g, tau)
        res[name] = dict(g=g, nest=nest, tau=tau, thr=thr, choice=choice, smp=smp, sh4=shares(D, smp, 4), sh3=shares(D, smp, 3))
        print('p%d %s tau %s thr %s choice %s (%.0fs)' % (point, name, tau, thr, choice, time.time() - t1), flush=True)
        if name == 'CURRENT':
            chk['max_mine_vs_egb_crossfit'] = float(np.abs(g - pst).max())
            mx_n = 0.0
            for j in range(5):
                nd = Sd['nested'][str(j)]
                for a, k in enumerate(res['keys']):
                    if D['fold'][a] != j:
                        mx_n = max(mx_n, abs(nd['%s|%d' % k][0] - nest[j][a]))
            chk['max_nested_vs_features_json'] = mx_n
            lg = json.load(open(OO + '/sys/belief3/SYS/p%d/_log.json' % point))
            chk['tau_equal_stored'] = all(abs(lg['tau_per_fold'][str(j)]['SYS'] - tau[j]) < 1e-12 for j in range(5))
            mg, dd, mi = 0.0, 0, 0
            for s, R in D['recs'].items():
                z = np.load(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (point, R['item']))
                i = np.where(D['scene'] == s)[0]
                assert z['objects'].tolist() == R['objects']
                mg = max(mg, float(np.abs(z['g'] - g[i]).max()))
                dd += int((z['d'] != smp[s]['d']).sum()); mi += int((z['member_index'] != smp[s]['idx']).sum())
            chk.update(max_g_vs_stored_npz=mg, d_mismatches=dd, member_index_mismatches=mi)
            print('p%d reproduction' % point, chk, flush=True)
        # ---- leak test: permute labels of held-out fold 0, rerun the whole pipeline
        yp = y.copy(); f0 = np.where(D['fold'] == 0)[0]
        yp[f0] = y[f0][np.random.default_rng(0).permutation(len(f0))]
        gp, nestp, _, _ = crossfit(name, D, yp)
        taup, _ = taus(D, nestp, yp)
        res[name]['leak'] = dict(max_abs_g_fold0=float(np.abs(gp[f0] - g[f0]).max()), tau0_same=taup[0] == tau[0],
                                 n_labels_changed=int((yp[f0] != y[f0]).sum()),
                                 max_abs_g_other_folds=float(np.abs(gp[D['fold'] != 0] - g[D['fold'] != 0]).max()))
        print('p%d %s leak' % (point, name), res[name]['leak'], flush=True)
        # ---- permutation importance (held-out folds, AUC on not-seen-moving pins)
        if name in ('G2-logistic', 'G2-trees', 'G3'):
            rng = np.random.default_rng(0)
            imp = np.zeros(len(G2_NAMES)); cnt = 0
            for j in range(5):
                te = np.where(D['fold'] == j)[0]
                sel = ~D['s'][te]
                if len(set(y[te][sel])) < 2:
                    continue
                base = auc(g[te][sel], y[te][sel])
                for rep in range(5):
                    cnt += 1
                    for c in range(len(G2_NAMES)):
                        Xp = D['Xg2'].copy(); Xp[te, c] = Xp[te, c][rng.permutation(len(te))]
                        imp[c] += base - auc(models[j].predict(D, te, Xp)[sel], y[te][sel])
            res[name]['importance'] = dict(zip(G2_NAMES, (imp / cnt).tolist()))
            print('p%d %s importance' % (point, name), sorted(res[name]['importance'].items(), key=lambda x: -x[1])[:5], flush=True)
    res['check'] = chk
    for k in list(D['recs']):
        pass
    pickle.dump(res, open(OUT + '/p%d.pkl' % point, 'wb'))
    print('p%d FINISHED %.0fs' % (point, time.time() - t0), flush=True)


def auc(p, y):
    p, y = np.asarray(p), np.asarray(y)
    a, b = p[y == 1], p[y == 0]
    return float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))


# ------------------------------------------------------------------------------------------------- table
def ci(bs):
    return np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)


def run_table():
    lines = ['point,row,block,metric,value,lo,hi']
    add = lambda k, row, blk, met, v, lo, hi: lines.append('%d,%s,%s,%s,%.4f,%.4f,%.4f' % (k, row, blk, met, v, lo, hi))
    summ = {}
    for k in (0, 2):
        R = pickle.load(open(OUT + '/p%d.pkl' % k, 'rb'))
        y, v, sc = R['y'], R['s'], R['scene']
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], o['object']): o for o in P if o['method'] == 'FROZEN'}
        assert all((fr[q]['split'] == 'visible') == bool(vv) for q, vv in zip(R['keys'], v))
        assert all(fr[q]['outcome'] == yy for q, yy in zip(R['keys'], y))
        # (a) resolution on not-seen-moving pins
        sel = np.where(~v)[0]
        recs = sorted(set(sc[sel])); ri = {s: i for i, s in enumerate(recs)}
        idx = np.random.default_rng(0).integers(0, len(recs), size=(10000, len(recs)))
        Cn = np.stack([np.bincount(r, minlength=len(recs)) for r in idx]).astype(float)
        ra = np.array([ri[sc[i]] for i in sel])
        A = {}
        for row in ROWS:
            g = R[row]['g'][sel]; yy = y[sel]
            pos, neg = np.where(yy == 1)[0], np.where(yy == 0)[0]
            Wm = np.zeros((len(recs), len(recs)))
            cmpm = (g[pos][:, None] > g[neg][None]) + 0.5 * (g[pos][:, None] == g[neg][None])
            np.add.at(Wm, (ra[pos][:, None].repeat(len(neg), 1), ra[neg][None].repeat(len(pos), 0)), cmpm)
            npos, nneg = np.bincount(ra[pos], minlength=len(recs)), np.bincount(ra[neg], minlength=len(recs))
            pt_auc = Wm.sum() / (npos.sum() * nneg.sum())
            bs_auc = ((Cn @ Wm) * Cn).sum(1) / ((Cn @ npos) * (Cn @ nneg))
            thr = np.array([R[row]['thr'][int(f)] for f in R['fold'][sel]])
            dd = (g >= thr).astype(float)
            X = np.zeros((len(recs), 4))
            np.add.at(X[:, 0], ra, dd * yy); np.add.at(X[:, 1], ra, yy); np.add.at(X[:, 2], ra, dd * (1 - yy)); np.add.at(X[:, 3], ra, 1 - yy)
            A[row] = (pt_auc, bs_auc, S2.agg(X, None), S2.agg(X, idx))
            lo, hi = ci(bs_auc); add(k, row, 'a_not_seen_moving', 'AUC', pt_auc, lo, hi)
            lo, hi = ci(A[row][3]); add(k, row, 'a_not_seen_moving', 'dprime_youden', A[row][2][2], lo[2], hi[2])
            add(k, row, 'a_not_seen_moving', 'H_youden', A[row][2][0], lo[0], hi[0]); add(k, row, 'a_not_seen_moving', 'F_youden', A[row][2][1], lo[1], hi[1])
            if row != 'CURRENT':
                lo, hi = ci(bs_auc - A['CURRENT'][1]); add(k, row + ' - CURRENT', 'a_not_seen_moving', 'dAUC', pt_auc - A['CURRENT'][0], lo, hi)
                bd = A[row][3][:, 2] - A['CURRENT'][3][:, 2]; lo, hi = ci(bd)
                add(k, row + ' - CURRENT', 'a_not_seen_moving', 'd_dprime_youden', A[row][2][2] - A['CURRENT'][2][2], lo, hi)
        # (b) sampler end states
        vset = S2.video_set(k)
        for conv, shk, keyset in (('K4_all1008', 'sh4', None), ('K3_video1007', 'sh3', vset)):
            ks = [q for q in R['keys'] if keyset is None or q in keyset]
            recs = sorted({q[0] for q in ks}); ri = {s: i for i, s in enumerate(recs)}
            idx = np.random.default_rng(0).integers(0, len(recs), size=(10000, len(recs)))
            X = {}
            for row in ROWS:
                M = np.zeros((len(recs), 4))
                for q in ks:
                    a = M[ri[q[0]]]
                    if fr[q]['outcome'] == 1:
                        a[0] += R[row][shk][q]; a[1] += 1
                    else:
                        a[2] += R[row][shk][q]; a[3] += 1
                X[row] = M
            for row in ROWS:
                pt, bs = S2.agg(X[row], None), S2.agg(X[row], idx); lo, hi = ci(bs)
                for c, met in enumerate(('H', 'F', 'dprime')):
                    add(k, row, 'b_' + conv, met, pt[c], lo[c], hi[c])
                summ[(k, row, conv)] = pt
                if row != 'CURRENT':
                    pt = S2.agg(X[row], None) - S2.agg(X['CURRENT'], None)
                    lo, hi = ci(S2.agg(X[row], idx) - S2.agg(X['CURRENT'], idx))
                    for c, met in enumerate(('dH', 'dF', 'd_dprime')):
                        add(k, row + ' - CURRENT', 'b_' + conv, met, pt[c], lo[c], hi[c])
                    summ[(k, row, conv, 'diff')] = (pt, lo, hi)
        for row in ROWS:
            L = R[row]['leak']
            lines.append('%d,%s,leak_fold0,max_abs_g_change,%.3g,,' % (k, row, L['max_abs_g_fold0']))
            lines.append('%d,%s,leak_fold0,tau0_unchanged,%d,,' % (k, row, int(L['tau0_same'])))
            lines.append('%d,%s,choice,tau_per_fold,%s,,' % (k, row, '/'.join('%.2f' % R[row]['tau'][j] for j in range(5))))
            if R[row]['choice'][0] is not None:
                lines.append('%d,%s,choice,n_trees_or_epochs_per_fold,%s,,' % (k, row, '/'.join(str(R[row]['choice'][j]) for j in range(5))))
            for f, val in sorted(R[row].get('importance', {}).items(), key=lambda x: -x[1]):
                lines.append('%d,%s,perm_importance_dAUC,%s,%.4f,,' % (k, row, f, val))
        for c, val in R['check'].items():
            lines.append('%d,CURRENT,reproduction,%s,%s,,' % (k, c, val))
    open(OO + '/tables/pr5_gate_headroom.csv', 'w').write('\n'.join(lines) + '\n')
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for row in ROWS[1:]:
            d = dict(time=time.strftime('%F %T'), method='PR5-' + row, probe=True, teacher='A0', points=[0, 2])
            for k in (0, 2):
                pt, lo, hi = summ[(k, row, 'K4_all1008', 'diff')]
                d['p%d_K4_H_F_dprime' % k] = [round(float(x), 4) for x in summ[(k, row, 'K4_all1008')]]
                d['p%d_K4_d_dprime_vs_CURRENT' % k] = [round(float(pt[2]), 4), round(float(lo[2]), 4), round(float(hi[2]), 4)]
            d['source'] = 'code/pr5_gate.py'
            fh.write(json.dumps(d) + '\n')
    print('wrote tables/pr5_gate_headroom.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, choices=[0, 2]); ap.add_argument('--table', action='store_true')
    a = ap.parse_args()
    run_table() if a.table else run_point(a.point)


if __name__ == '__main__':
    main()
