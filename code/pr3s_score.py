"""PR3s scorer (card cards/PR3s_score_latent_probe.md; decision.md C22; PROBE, exploratory, TRAIN dev only, no verdict words).
Reads the outputs of the UNCHANGED code/pr3_probe.py (probes/pr3/preds_p{k}.json: 18 hidden-state cells + C1/C2/C3, cross-fitted
p per object) and adds, on the SAME objects, folds and recording-bootstrap resamples:
  (a) geometry only = pr3_probe C2 (token row, column, distance to the ball centroid at the look end; the plan's geometry);
  (b) VAE latents of the look frames at the object's tokens (code/pr3s_vae.py; 128 dims), same pipeline as the probe
      (impute -> standardise -> PCA 64 -> L2 logistic, C nested, cross-fitted by layout fold);
  (c) the physics teacher: A0 share q and the SYS gate score p_star (sys/belief3/features_A0_p{k}.json; no fitting here;
      p_star is cross-fitted by layout fold upstream); d-prime calls at 0.5 like the probe;
  paired differences probe - baseline in the same 10,000 recording resamples (fresh default_rng(0) per point, as pr3_probe);
  label-permutation null (200 permutations within recording, default_rng(1)) for the pre-fixed headline cell (block 15, step 15,
  return): the whole crossfit (C selection included) is rerun on permuted labels and scored against the permuted labels;
  scaler/PCA are label-free, so they are cached per split (checked: identity permutation reproduces the stored predictions).
Writes tables/pr3_latent_probe.csv, tables/pr3_latent_probe_headline.csv, probes/pr3s/perm_null_p{k}.json (refuses to overwrite).
    OMP_NUM_THREADS=2 PYTHONPATH= $B/env/video/bin/python pr3s_score.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '2'
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pr3_probe as P               # noqa: E402

OO = P.OO
NPERM = 200
TABLE = OO + '/tables/pr3_latent_probe.csv'
HEADT = OO + '/tables/pr3_latent_probe_headline.csv'
HEADNAME = 'middle_depth.middle_step.return'


def boot(p, y, rec, fold):
    """as pr3_probe.score, plus the bootstrap vectors (d-prime, pooled AUC, within-fold AUC) for paired differences"""
    recs = sorted(set(rec)); ix = {s: i for i, s in enumerate(recs)}; ri = np.array([ix[s] for s in rec])
    c = p >= 0.5; t = y == 1
    X = np.zeros((len(recs), 4))
    np.add.at(X, ri, np.stack([c & t, t, c & ~t, ~t], 1).astype(float))
    h, nm, fa, ns = X.sum(0)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(recs), size=(P.B, len(recs)))
    M = np.zeros((P.B, len(recs))); np.add.at(M, (np.repeat(np.arange(P.B), len(recs)), idx.ravel()), 1)
    S = M @ X
    Db = P.dprime(S[:, 0], S[:, 1], S[:, 2], S[:, 3])
    Ab = P.auc_w(p, y, M[:, ri]); Afb = P.auc_within_fold(p, y, M[:, ri], fold)
    return dict(H=h / nm, F=fa / ns, d=float(P.dprime(h, nm, fa, ns)), auc=float(P.auc_w(p, y, np.ones(len(y)))),
                aucf=float(P.auc_within_fold(p, y, np.ones(len(y)), fold)), Db=Db, Ab=Ab, Afb=Afb, n_rec=len(recs))


def ci(v):
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


# ------------------------------------------------------------------ cached crossfit (labels change, features do not)
def build_cache(X, fold):
    cache = {}
    for K in sorted(set(fold)):
        tr, te = fold != K, fold == K
        inner = []
        for j in sorted(set(fold[tr])):
            a, b = tr & (fold != j), tr & (fold == j)
            Za, f = P.prep_fit(X[a], True)
            inner.append((a, b, Za, f(X[b])))
        Za, f = P.prep_fit(X[tr], True)
        cache[K] = (tr, te, inner, Za, f(X[te]))
    return cache


def crossfit_cached(cache, y, n):
    p = np.full(n, np.nan)
    for K, (tr, te, inner, Za, Zte) in cache.items():
        loss = np.zeros(len(P.CGRID))
        for a, b, Zia, Zib in inner:
            for ci_, C in enumerate(P.CGRID):
                pb = np.clip(P.proba(P.fit_lr(Zia, y[a], C), Zib, y[a]), 1e-12, 1 - 1e-12)
                loss[ci_] -= np.sum(y[b] * np.log(pb) + (1 - y[b]) * np.log(1 - pb))
        C = float(P.CGRID[int(np.argmin(loss))])
        p[te] = P.proba(P.fit_lr(Za, y[tr], C), Zte, y[tr])
    return p


def main():
    for f in (TABLE, HEADT):
        if os.path.exists(f):
            sys.exit('refusing to overwrite ' + f)
    t0 = time.time()
    rows = ['point,variant,kind,depth_block,step,frame_kind,n_rec,n_obj,n_moved,H,F,dprime,d_lo,d_hi,auc,auc_lo,auc_hi,'
            'auc_within_fold,aucwf_lo,aucwf_hi,'
            'dAUC_vs_a,dAUC_vs_a_lo,dAUC_vs_a_hi,dAUC_vs_b,dAUC_vs_b_lo,dAUC_vs_b_hi,dAUC_vs_cq,dAUC_vs_cq_lo,dAUC_vs_cq_hi,'
            'dAUCwf_vs_a,dAUCwf_vs_a_lo,dAUCwf_vs_a_hi,dAUCwf_vs_b,dAUCwf_vs_b_lo,dAUCwf_vs_b_hi,dAUCwf_vs_cq,dAUCwf_vs_cq_lo,dAUCwf_vs_cq_hi,'
            'dd_vs_a,dd_vs_a_lo,dd_vs_a_hi,dd_vs_b,dd_vs_b_lo,dd_vs_b_hi,dd_vs_cq,dd_vs_cq_lo,dd_vs_cq_hi']
    head = ['point,quantity,value,lo,hi,note']
    for point in (0, 2):
        L = P.load(point, P.OO + '/probes/pr3/feats')
        y, fold, rec, keys = L['y'], L['fold'], L['rec'], L['keys']
        kk = ['%s|%d' % q for q in keys]
        pr = json.load(open(OO + '/probes/pr3/preds_p%d.json' % point))['preds']
        S = {}
        for name, d in pr.items():
            if name == 'C3_not_seen_moving' and len(d) != len(kk):
                continue                                          # subset control: in pr3_probe's own table only
            assert set(d) == set(kk), name
            S[name] = np.array([d[k] for k in kk])
        # (b) VAE latents
        V = {}
        vd = Path(OO) / 'probes/pr3s/vae' / ('p%d' % point)
        for f in sorted(os.listdir(vd)):
            if f.endswith('.npz') and '.tmp' not in f:
                z = np.load(vd / f); s = str(z['scene'])
                for o, v in zip(z['objects'], z['vfeat']):
                    V['%s|%d' % (s, int(o))] = v
        assert all(k in V for k in kk), 'VAE features missing for %d objects' % sum(k not in V for k in kk)
        XV = np.stack([V[k] for k in kk])
        S['b_vae_look_latents'], chv = P.crossfit(XV, y, fold)
        # (c) physics teacher
        Fj = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % point))['rows']
        T = {'%s|%d' % (r['scene'], int(r['object'])): r for r in Fj}
        assert all(k in T for k in kk)
        assert all(float(T[k]['y']) == yy and int(T[k]['fold']) == ff for k, yy, ff in zip(kk, y, fold))
        S['c_teacher_share_q'] = np.array([T[k]['q'] for k in kk])
        S['c_SYS_gate_p_star'] = np.array([T[k]['p_star'] for k in kk])
        R = {name: boot(p, y, rec, fold) for name, p in S.items()}
        base = {'a': R['C2_geometry_only'], 'b': R['b_vae_look_latents'], 'cq': R['c_teacher_share_q']}
        print('+%d scored %d variants (%.0f s); VAE C by fold %s' % (point, len(R), time.time() - t0, chv), flush=True)

        def kind(n):
            return ('hidden_state_cell' if '_depth.' in n else 'baseline_a_geometry' if n.startswith('C2') else 'baseline_b_vae' if n.startswith('b_')
                    else 'baseline_c_physics' if n.startswith('c_') else 'control')
        cells = [n for n in S if '_depth.' in n]
        for name, r in R.items():
            if '_depth.' in name:
                dn, sn, fk = name.split('.')
                db = {'first_depth': 5, 'middle_depth': 15, 'last_depth': 25}[dn]; st = {'first_step': 0, 'middle_step': 15, 'last_step': 29}[sn]
            else:
                db, st, fk = '', '', 'look' if name.startswith(('C2', 'b_', 'c_')) else ''
            out = [point, name, kind(name), db, st, fk, r['n_rec'], len(y), int(y.sum()), '%.4f' % r['H'], '%.4f' % r['F'],
                   '%.4f' % r['d'], *('%.4f' % x for x in ci(r['Db'])), '%.4f' % r['auc'], *('%.4f' % x for x in ci(r['Ab'])),
                   '%.4f' % r['aucf'], *('%.4f' % x for x in ci(r['Afb']))]
            for met, key in (('auc', 'Ab'), ('aucf', 'Afb'), ('d', 'Db')):
                for bn in ('a', 'b', 'cq'):
                    b = base[bn]
                    out += ['%.4f' % (r[met] - b[met]), *('%.4f' % x for x in ci(r[key] - b[key]))]
            rows.append(','.join(str(x) for x in out))
        # best cell (not nested)
        best = max(cells, key=lambda n: R[n]['auc'])
        bestf = max(cells, key=lambda n: R[n]['aucf'])
        # permutation null, headline cell
        Xh = L['X'][:, P.HEAD[0], P.HEAD[1], P.HEAD[2]]
        cache = build_cache(Xh, fold)
        p_id = crossfit_cached(cache, y, len(y))
        chk = float(np.max(np.abs(p_id - S[HEADNAME])))
        assert chk < 1e-8, chk
        rng = np.random.default_rng(1)
        recs = sorted(set(rec)); groups = [np.nonzero(rec == s)[0] for s in recs]
        na, nf = [], []
        for it in range(NPERM):
            yp = y.copy()
            for g in groups:
                yp[g] = y[rng.permutation(g)]
            pp = crossfit_cached(cache, yp, len(y))
            na.append(float(P.auc_w(pp, yp, np.ones(len(y))))); nf.append(float(P.auc_within_fold(pp, yp, np.ones(len(y)), fold)))
            if it % 20 == 0:
                print('  perm %d (%.0f s)' % (it, time.time() - t0), flush=True)
        na, nf = np.array(na), np.array(nf)
        rh = R[HEADNAME]
        Path(OO + '/probes/pr3s').mkdir(parents=True, exist_ok=True)
        pn = Path(OO + '/probes/pr3s/perm_null_p%d.json' % point)
        if pn.exists():
            sys.exit('refusing to overwrite %s' % pn)
        pn.write_text(json.dumps(dict(point=point, cell=HEADNAME, nperm=NPERM, seed=1, identity_check_max_abs=chk,
                                      null_auc=na.tolist(), null_auc_within_fold=nf.tolist(), obs_auc=rh['auc'], obs_auc_within_fold=rh['aucf'])))
        hh = []
        for nm_, lab in ((HEADNAME, 'probe (pre-fixed headline: block 15, step 15, return)'), ('C2_geometry_only', '(a) geometry only'),
                         ('b_vae_look_latents', '(b) VAE look latents'), ('c_teacher_share_q', '(c) physics teacher share q'),
                         ('c_SYS_gate_p_star', '(c) SYS gate p_star'), ('C1_shuffled_within_recording', 'C1 probe fitted on within-recording shuffled labels')):
            r = R[nm_]
            hh += ['%d,%s AUC,%.4f,%.4f,%.4f,%s' % (point, nm_, r['auc'], *ci(r['Ab']), lab),
                   '%d,%s AUC_within_fold,%.4f,%.4f,%.4f,%s' % (point, nm_, r['aucf'], *ci(r['Afb']), lab),
                   '%d,%s dprime,%.4f,%.4f,%.4f,%s (H %.3f F %.3f; call at 0.5)' % (point, nm_, r['d'], *ci(r['Db']), lab, r['H'], r['F'])]
        for bn, bname in (('a', 'C2_geometry_only'), ('b', 'b_vae_look_latents'), ('cq', 'c_teacher_share_q'), ('cS', 'c_SYS_gate_p_star')):
            b = R[bname]
            for met, key in (('auc', 'Ab'), ('aucf', 'Afb'), ('d', 'Db')):
                hh.append('%d,probe - %s %s,%.4f,%.4f,%.4f,paired recording bootstrap' % (point, bname, met, rh[met] - b[met], *ci(rh[key] - b[key])))
        hh.append('%d,perm null AUC (mean; 2.5/97.5 pct),%.4f,%.4f,%.4f,%d perms within recording; obs %.4f; p = %.4f' % (
            point, na.mean(), *np.percentile(na, [2.5, 97.5]), NPERM, rh['auc'], (1 + np.sum(na >= rh['auc'])) / (NPERM + 1)))
        hh.append('%d,perm null AUC_within_fold (mean; 2.5/97.5 pct),%.4f,%.4f,%.4f,obs %.4f; p = %.4f' % (
            point, nf.mean(), *np.percentile(nf, [2.5, 97.5]), rh['aucf'], (1 + np.sum(nf >= rh['aucf'])) / (NPERM + 1)))
        for lab, n in (('best cell by pooled AUC (best of 18; selection not nested)', best), ('best cell by AUC_within_fold (best of 18; not nested)', bestf)):
            r = R[n]
            hh.append('%d,%s: %s AUC,%.4f,%.4f,%.4f,' % (point, lab, n, r['auc'], *ci(r['Ab'])))
            hh.append('%d,%s: %s AUC_within_fold,%.4f,%.4f,%.4f,' % (point, lab, n, r['aucf'], *ci(r['Afb'])))
            for bn, bname in (('a', 'C2_geometry_only'), ('b', 'b_vae_look_latents'), ('cq', 'c_teacher_share_q')):
                b = R[bname]
                hh.append('%d,%s - %s AUC_within_fold,%.4f,%.4f,%.4f,best of 18 not nested' % (point, n, bname, r['aucf'] - b['aucf'], *ci(r['Afb'] - b['Afb'])))
        head += hh
        print('\n'.join(hh), flush=True)
    Path(TABLE).write_text('\n'.join(rows) + '\n'); Path(HEADT).write_text('\n'.join(head) + '\n')
    print('wrote', TABLE, HEADT, '(%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        main()
