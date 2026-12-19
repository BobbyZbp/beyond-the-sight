"""PR3 CPU probe (decision.md C22; card cards/PR3_probe_latent.md; PROBE = exploratory, no verdict words).
Reads the hook features of code/pr3_extract.py (probes/pr3/feats/p{k}/<scene__>.npz) and fits, per point (+0, +2) and per cell
(3 depths x 3 steps x 2 frame kinds = 18 cells, all reported), a linear probe for "this object really moved":
  - objects: truth objects (FROZEN rows of T2/scores/pins_p{k}.json: outcome, fell, split) that are also in the real-frame
    read-out pin set (T3/readout_real.json; the 1,007-object set of C15/C18);
  - model: mean-imputation -> standardisation -> PCA to 64 dimensions -> L2 logistic regression (lbfgs); all fitted on the
    training folds only;
  - cross-fitting: by layout fold (data/gs_physics/roles/folds_by_layout_177_minimal.json, 5 folds): each recording's
    prediction comes from the probe fitted on the other 4 folds;
  - regularisation: C in CGRID = 1e-4 ... 1e2 (7 values, fixed), chosen inside the 4 training folds by nested leave-one-fold-out,
    criterion = summed log-loss over the inner held-out folds (ties -> smaller C); scaler and PCA refitted in every inner fit.
Score (conventions of code/g1_resolution.py): call moved if cross-fitted p >= 0.5; H, F pooled over objects; d-prime =
Phi^-1((hits+.5)/(n_moved+1)) - Phi^-1((fa+.5)/(n_stayed+1)); threshold-free AUC; CIs = bootstrap over recordings, 10,000
resamples, a fresh numpy default_rng(0) per point x cell, percentiles 2.5/97.5 (resamples without moved/stayed objects are dropped
for that ratio's CI only).
Headline (pre-chosen, written before any run): cell (middle depth = block 15, middle step = 15, frame kind 'return'), at +0
(comparison: generated video d-prime 0.00, C18) and at +2 (base video 0.34). The other 17 cells form the table; none is
selected afterwards. Controls (same pipeline, on the headline cell's features unless stated):
  C1 labels permuted within each recording (default_rng(0)) for fitting and C selection; scored against the TRUE labels;
  C2 geometry only, no model features: token-grid row and column of the object's mask centroid and its distance to the ball
     centroid at the last look frame (token units); 3 dimensions, so no PCA;
  C3 objects not seen moving during the look (FROZEN split == 'undecided'), fitted and scored on that subset only
     (at +0 every object is undecided, so C3 = the headline cell there).
    PYTHONPATH= $B/env/video/bin/python pr3_probe.py [--feats DIR] [--table CSV] [--preds DIR] [--points 0,2] [--force]
    PYTHONPATH= $B/env/video/bin/python pr3_probe.py --make-synthetic DIR     (writes fake npz with a known planted signal)
Writes tables/pr3_latent_probe.csv and probes/pr3/preds_p{k}.json (refuses to overwrite without --force).
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
B = 10000
CGRID = 10.0 ** np.arange(-4, 3)
NPCA = 64
DEPTH_NAMES = ('first', 'middle', 'last')
STEP_NAMES = ('first', 'middle', 'last')
KINDS = ('look', 'return')
HEAD = (1, 1, 1)                     # (depth index, step index, kind index) = block 15, step 15, return


# ------------------------------------------------------------------ data
def truth(point):
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
    real = json.load(open(OO + '/T3/readout_real.json'))['pins']
    rs = {(s, int(o)) for s, d in real.items() for o in d}
    t = {(o['scene'], int(o['object'])): (float(o['outcome']), float(o['fell']), o['split']) for o in P if o['method'] == 'FROZEN'}
    return {q: v for q, v in t.items() if q in rs}, len(t)


def load(point, feats):
    T, n_truth = truth(point)
    fold = {s: int(v) for s, v in json.load(open(FOLDS))['fold'].items()}
    d = Path(feats) / ('p%d' % point)
    files = sorted(f for f in os.listdir(d) if f.endswith('.npz') and '.tmp' not in f) if d.exists() else []
    X, G, keys, meta = [], [], [], None
    for f in files:
        z = np.load(d / f)
        s = str(z['scene'])
        for i, o in enumerate(z['objects']):
            q = (s, int(o))
            if q not in T:
                continue
            X.append(z['feats'][i].astype(np.float32))
            G.append([z['obj_rc'][i][0], z['obj_rc'][i][1], z['dist_ball'][i]])
            keys.append(q)
        if meta is None:
            meta = dict(depths=[int(x) for x in z['depths']], steps=[int(x) for x in z['steps']], dry=bool(z['dry']), D=int(z['hidden_dim']))
    recs = sorted({q[0] for q in keys})
    y = np.array([T[q][0] for q in keys]); split = np.array([T[q][2] for q in keys])
    info = dict(point=point, npz=len(files), recordings=len(recs), objects=len(keys), truth_objects=n_truth, truth_and_readout=len(T),
                truth_and_readout_in_npz_recordings=sum(1 for q in T if q[0] in set(recs)))
    return dict(X=np.stack(X), G=np.array(G, float), y=y, split=split, keys=keys, rec=np.array([q[0] for q in keys]),
                fold=np.array([fold[q[0]] for q in keys]), meta=meta, info=info)


# ------------------------------------------------------------------ probe
def prep_fit(Xa, use_pca):
    from sklearn.decomposition import PCA
    mu = np.nanmean(Xa, 0); mu = np.where(np.isfinite(mu), mu, 0.0)
    Xa = np.where(np.isfinite(Xa), Xa, mu)
    m, sd = Xa.mean(0), Xa.std(0); sd = np.where(sd > 1e-8, sd, 1.0)
    Z = (Xa - m) / sd
    pca = None
    if use_pca:
        pca = PCA(n_components=min(NPCA, Z.shape[0] - 1, Z.shape[1]), svd_solver='full', random_state=0).fit(Z)
        Z = pca.transform(Z)

    def tr(Xb):
        Xb = np.where(np.isfinite(Xb), Xb, mu)
        Zb = (Xb - m) / sd
        return pca.transform(Zb) if pca is not None else Zb
    return Z, tr


def fit_lr(Z, y, C):
    from sklearn.linear_model import LogisticRegression
    if len(np.unique(y)) < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return LogisticRegression(C=C, penalty='l2', solver='lbfgs', max_iter=5000).fit(Z, y)


def proba(lr, Z, y_train):
    return lr.predict_proba(Z)[:, 1] if lr is not None else np.full(len(Z), float(np.mean(y_train)))


def crossfit(X, y, fold, use_pca=True, y_fit=None):
    """-> cross-fitted p (n,), chosen C per outer fold. y_fit: labels used for fitting / selection (C1), default y."""
    y_fit = y if y_fit is None else y_fit
    p = np.full(len(y), np.nan); chosen = {}
    for K in sorted(set(fold)):
        tr, te = fold != K, fold == K
        loss = np.zeros(len(CGRID))
        for j in sorted(set(fold[tr])):
            a, b = tr & (fold != j), tr & (fold == j)
            Za, f = prep_fit(X[a], use_pca); Zb = f(X[b])
            for ci, C in enumerate(CGRID):
                pb = np.clip(proba(fit_lr(Za, y_fit[a], C), Zb, y_fit[a]), 1e-12, 1 - 1e-12)
                loss[ci] -= np.sum(y_fit[b] * np.log(pb) + (1 - y_fit[b]) * np.log(1 - pb))
        C = float(CGRID[int(np.argmin(loss))])
        Za, f = prep_fit(X[tr], use_pca)
        p[te] = proba(fit_lr(Za, y_fit[tr], C), f(X[te]), y_fit[tr]); chosen[int(K)] = C
    assert np.isfinite(p).all()
    return p, chosen


# ------------------------------------------------------------------ scoring
def dprime(h, nm, fa, ns):
    return norm.ppf((h + .5) / (nm + 1)) - norm.ppf((fa + .5) / (ns + 1))


def auc_w(s, y, W):
    """weighted AUC (ties count 1/2); W (n,) or (B, n)"""
    o = np.argsort(s, kind='mergesort'); s, y, W = s[o], y[o], W[..., o]
    _, start = np.unique(s, return_index=True)
    gp = np.add.reduceat(W * y, start, axis=-1); gn = np.add.reduceat(W * (1 - y), start, axis=-1)
    below = np.cumsum(gn, -1) - gn
    with np.errstate(invalid='ignore', divide='ignore'):
        return (gp * (below + .5 * gn)).sum(-1) / (gp.sum(-1) * gn.sum(-1))


def auc_within_fold(s, y, W, fold):
    """diagnostic: AUC over (moved, stayed) pairs of the SAME layout fold only (removes the fold-intercept artefact of pooled
    cross-fitted predictions, which pushes a null probe's pooled AUC below 0.5)"""
    num = den = 0.0
    for K in sorted(set(fold)):
        m = fold == K
        if len(np.unique(y[m])) < 2:
            continue
        a = auc_w(s[m], y[m], W[..., m])
        d = (W[..., m] * y[m]).sum(-1) * (W[..., m] * (1 - y[m])).sum(-1)
        num = num + np.nan_to_num(a) * d; den = den + d
    with np.errstate(invalid='ignore', divide='ignore'):
        return num / den


def score(p, y, rec, fold):
    recs = sorted(set(rec)); ix = {s: i for i, s in enumerate(recs)}; ri = np.array([ix[s] for s in rec])
    c = p >= 0.5; t = y == 1
    X = np.zeros((len(recs), 4))
    np.add.at(X, ri, np.stack([c & t, t, c & ~t, ~t], 1).astype(float))
    h, nm, fa, ns = X.sum(0)
    rng = np.random.default_rng(0)                       # fresh per point x cell (g1_resolution.py)
    idx = rng.integers(0, len(recs), size=(B, len(recs)))
    M = np.zeros((B, len(recs))); np.add.at(M, (np.repeat(np.arange(B), len(recs)), idx.ravel()), 1)
    S = M @ X
    with np.errstate(invalid='ignore', divide='ignore'):
        Hb = np.where(S[:, 1] > 0, S[:, 0] / S[:, 1], np.nan); Fb = np.where(S[:, 3] > 0, S[:, 2] / S[:, 3], np.nan)
    Db = dprime(S[:, 0], S[:, 1], S[:, 2], S[:, 3])
    Ab = auc_w(p, y, M[:, ri]); Afb = auc_within_fold(p, y, M[:, ri], fold)
    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    return dict(n_rec=len(recs), n_obj=len(y), n_moved=int(nm), n_stayed=int(ns), H=h / nm, F=fa / ns, dprime=float(dprime(h, nm, fa, ns)),
                Hci=ci(Hb), Fci=ci(Fb), dci=ci(Db), auc=float(auc_w(p, y, np.ones(len(y)))), aci=ci(Ab),
                aucf=float(auc_within_fold(p, y, np.ones(len(y)), fold)), afci=ci(Afb))


# ------------------------------------------------------------------ synthetic data (known answer)
def make_synthetic(out, delta=1.0, D=1536):
    """fake npz files in the real format for every dev recording at +0 and +2: features = 20 latent factors (sd 5 .. 1.5) mapped
    into D dims + unit noise; planted signal ONLY in the headline cell: factor 3 shifted by delta x its sd for moved objects
    (expected d-prime ~ delta x s3 / sqrt(s3^2 + 1) ~ 0.97 delta); the other 17 cells and the geometry carry no signal."""
    rng = np.random.default_rng(123)
    Q = np.linalg.qr(rng.normal(size=(D, 20)))[0].T                # (20, D) orthonormal rows
    sdev = np.linspace(5, 1.5, 20)
    for point in (0, 2):
        T, _ = truth(point)
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
        objs = {}
        for o in P:
            if o['method'] == 'FROZEN':
                objs.setdefault(o['scene'], []).append(int(o['object']))
        d = Path(out) / ('p%d' % point); d.mkdir(parents=True, exist_ok=True)
        for s, ob in sorted(objs.items()):
            n = len(ob); y = np.array([T.get((s, k), (0.0,))[0] for k in ob])
            F = np.zeros((n, 3, 3, 2, D), np.float32)
            for di in range(3):
                for si in range(3):
                    for ki in range(2):
                        Z = rng.normal(size=(n, 20)) * sdev
                        if (di, si, ki) == HEAD:
                            Z[:, 3] += delta * sdev[3] * y
                        F[:, di, si, ki] = Z @ Q + rng.normal(size=(n, D))
            rc = rng.uniform(0, 30, size=(n, 2))
            np.savez(d / (s.replace('/', '__') + '.npz'), feats=F.astype(np.float16), objects=np.array(ob), obj_rc=rc, ball_rc=np.array([15., 30.]),
                     dist_ball=np.sqrt(((rc - [15, 30]) ** 2).sum(1)), depths=np.array([5, 15, 25]), steps=np.array([0, 15, 29]), scene=s,
                     point=point, dry=True, hidden_dim=D, synthetic=True)
    print('synthetic npz written to', out, '| expected headline d-prime ~ %.2f, AUC ~ %.2f; other cells ~ 0 / 0.5' % (
        delta * sdev[3] / np.sqrt(sdev[3] ** 2 + 1), norm.cdf(delta * sdev[3] / np.sqrt(sdev[3] ** 2 + 1) / np.sqrt(2))))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feats', default=OO + '/probes/pr3/feats'); ap.add_argument('--table', default=OO + '/tables/pr3_latent_probe.csv')
    ap.add_argument('--preds', default=OO + '/probes/pr3'); ap.add_argument('--points', default='0,2'); ap.add_argument('--force', action='store_true')
    ap.add_argument('--make-synthetic', default='')
    a = ap.parse_args()
    if a.make_synthetic:
        return make_synthetic(a.make_synthetic)
    if os.path.exists(a.table) and not a.force:
        sys.exit('refusing to overwrite %s (use --force)' % a.table)
    cols = ('point,variant,depth_block,step,frame_kind,headline,n_rec,n_obj,n_moved,n_stayed,H,H_lo,H_hi,F,F_lo,F_hi,dprime,d_lo,d_hi,'
            'auc,auc_lo,auc_hi,auc_within_fold,aucwf_lo,aucwf_hi,C_by_fold,features')
    lines = [cols]
    t0 = time.time()
    for point in [int(x) for x in a.points.split(',')]:
        L = load(point, a.feats)
        print('+%d' % point, json.dumps(L['info']), L['meta'])
        if L['info']['recordings'] < 126:
            print('NOTE +%d: only %d of 126 recordings have features; the table covers those' % (point, L['info']['recordings']))
        X, y, fold, rec = L['X'], L['y'], L['fold'], L['rec']
        preds = {}

        def row(name, db, st, kind, head, p, sel, chosen, feat):
            r = score(p, y[sel], rec[sel], fold[sel])
            preds[name] = {'%s|%d' % q: float(v) for q, v in zip([k for k, s_ in zip(L['keys'], sel) if s_], p)}
            lines.append('+%d,%s,%s,%s,%s,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s,%s' % (
                point, name, db, st, kind, head, r['n_rec'], r['n_obj'], r['n_moved'], r['n_stayed'], r['H'], *r['Hci'], r['F'], *r['Fci'],
                r['dprime'], *r['dci'], r['auc'], *r['aci'], r['aucf'], *r['afci'], '/'.join('%g' % chosen[k] for k in sorted(chosen)), feat))
            print(lines[-1], '(%.0f s)' % (time.time() - t0), flush=True)
        allsel = np.ones(len(y), bool)
        for di in range(3):
            for si in range(3):
                for ki in range(2):
                    p, ch = crossfit(X[:, di, si, ki], y, fold)
                    head = int((di, si, ki) == HEAD)
                    row('%s_depth.%s_step.%s' % (DEPTH_NAMES[di], STEP_NAMES[si], KINDS[ki]), L['meta']['depths'][di], L['meta']['steps'][si],
                        KINDS[ki], head, p, allsel, ch, 'hidden_state_pca%d' % NPCA)
        Xh = X[:, HEAD[0], HEAD[1], HEAD[2]]
        rng = np.random.default_rng(0); yp = y.copy()             # C1: labels permuted within each recording
        for s in sorted(set(rec)):
            i = np.nonzero(rec == s)[0]; yp[i] = y[rng.permutation(i)]
        p, ch = crossfit(Xh, y, fold, y_fit=yp)
        row('C1_shuffled_within_recording', L['meta']['depths'][1], L['meta']['steps'][1], 'return', 0, p, allsel, ch, 'headline cell; labels permuted for fitting')
        p, ch = crossfit(L['G'], y, fold, use_pca=False)
        row('C2_geometry_only', '', '', 'look_end', 0, p, allsel, ch, 'token row+col+distance to ball (no PCA)')
        u = L['split'] == 'undecided'
        p, ch = crossfit(Xh[u], y[u], fold[u])
        row('C3_not_seen_moving', L['meta']['depths'][1], L['meta']['steps'][1], 'return', 0, p, u, ch, 'headline cell; FROZEN split undecided (%d of %d)' % (u.sum(), len(u)))
        pp = Path(a.preds) / ('preds_p%d.json' % point)
        if pp.exists() and not a.force:
            sys.exit('refusing to overwrite %s' % pp)
        pp.write_text(json.dumps(dict(point=point, info=L['info'], meta=L['meta'], preds=preds)))
    Path(a.table).parent.mkdir(parents=True, exist_ok=True)
    Path(a.table).write_text('\n'.join(lines) + '\n')
    print('wrote', a.table, '(%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
