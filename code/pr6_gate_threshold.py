"""PR6 probe (decision.md C22; card cards/PR6_probe_gate_vs_threshold.md): does the learned gate add anything over ONE threshold on
the physics teacher's own share p, and the bias / resolution split (d', criterion c) of every existing row.
PROBE, exploratory; TRAIN dev only; reads no TEST file; CPU, single process; writes only new files:
tables/pr6_gate_threshold.csv, tables/pr6_bias_resolution.csv (refuses to overwrite) and appends logs/method_variants.jsonl.
Choices fixed before running: methods/pr6_gate_threshold.md. Reuses code/pr1_headroom.py (stored rows, sampler, K3/video1007
convention) and code/pr5_gate.py (nesting, Youden / S2.choose rule, AUC bootstrap).
    PYTHONPATH=$B/deps/code/rfr-v2-stage0 $B/env/rfr/bin/python pr6_gate_threshold.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json, sys, time
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief as SB              # noqa: E402
import sys_belief2 as S2             # noqa: E402
import score_video as SV             # noqa: E402

H = E.H
OO = E.OO
POINTS = (0, 2, 8)
BOOT = 10000
TAUS = S2.TAUS
GOLD = {(0, 'SYS'): (0.6065, 0.1908, 1.1427), (0, 'NAIVE'): (0.4829, 0.2577, 0.6065),
        (2, 'SYS'): (0.7644, 0.1793, 1.6345), (2, 'NAIVE'): (0.7577, 0.2248, 1.4516),
        (8, 'SYS'): (0.9198, 0.0543, 2.9948), (8, 'NAIVE'): (0.9148, 0.1091, 2.5921)}
STATE_ROWS = ('SYS', 'T-YOUDEN', 'T-MATCHF', 'T-CAL', 'NAIVE')
VIDEO_ROWS = ('REAL', 'BASE', 'LORA_D', 'FROZEN_VIDEO')
SUBSETS = ('all', 'not_seen_moving')
T_GATE = OO + '/tables/pr6_gate_threshold.csv'
T_BR = OO + '/tables/pr6_bias_resolution.csv'


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def platt_fit(p, y):
    return E.fit_logit(np.column_stack([np.ones(len(p)), logit(p)]), y)


def platt_pred(w, p):
    return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(p)), logit(p)]) @ w)))


def choose_sys(score, v, y, tr):
    vals = [(t,) + S2.rates((v | (score >= t))[tr], y[tr]) for t in TAUS]
    return S2.choose(vals)[0]


def auc_parts(g, y, ra, nrec):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    Wm = np.zeros((nrec, nrec))
    cmpm = (g[pos][:, None] > g[neg][None]) + 0.5 * (g[pos][:, None] == g[neg][None])
    np.add.at(Wm, (ra[pos][:, None].repeat(len(neg), 1), ra[neg][None].repeat(len(pos), 0)), cmpm)
    return Wm, np.bincount(ra[pos], minlength=nrec), np.bincount(ra[neg], minlength=nrec)


def ci(bs):
    return np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)


def crit(S):
    """S (..., 4) summed [sum s moved, n moved, sum s stayed, n stayed] -> d', c with the +0.5/+1 correction"""
    zh = norm.ppf((S[..., 0] + .5) / (S[..., 1] + 1)); zf = norm.ppf((S[..., 2] + .5) / (S[..., 3] + 1))
    return np.stack([zh - zf, -(zh + zf) / 2], -1)


def run_point(k, G, BR, LOG, checks):
    floor = H.d_floor()
    its = E.items_for(k)
    Fj = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % k))
    rows = Fj['rows']
    lg = json.load(open(OO + '/sys/belief3/SYS/p%d/_log.json' % k))
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
    fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
    vset = S2.video_set(k)
    # ---- arrays over all scored pins (1,008), sorted by scene as the features file
    order = []
    for s in sorted(its):
        order += [r for r in rows if r['scene'] == s]
    rows = order
    keys = [(r['scene'], int(r['object'])) for r in rows]
    y = np.array([float(r['y']) for r in rows]); v = np.array([r['s'] == 'mover' for r in rows])
    fold = np.array([int(r['fold']) for r in rows]); scene = np.array([r['scene'] for r in rows])
    g = np.array([r['p_star'] for r in rows]); p = np.array([r['q'] for r in rows])
    for q, yy, vv in zip(keys, y, v):
        assert float(fr[q]['outcome']) == yy and (fr[q]['split'] == 'visible') == bool(vv)
    nest_g = {j: np.array([Fj['nested'][str(j)]['%s|%d' % q][0] if fold[a] != j else np.nan for a, q in enumerate(keys)])
              for j in range(5)}
    # ---- scores and thresholds per row
    tau = {'SYS': {j: lg['tau_per_fold'][str(j)]['SYS'] for j in range(5)}}
    tau_chk = all(abs(choose_sys(np.nan_to_num(nest_g[j], nan=-1), v, y, fold != j) - tau['SYS'][j]) < 1e-12 for j in range(5))
    checks.append('%d,stored_tau_equals_S2choose_on_stored_nested_g,%s' % (k, tau_chk))
    score = {'SYS': g, 'T-YOUDEN': p, 'T-MATCHF': p}
    tau['T-YOUDEN'] = {j: choose_sys(p, v, y, fold != j) for j in range(5)}
    tau['T-MATCHF'], fgate = {}, {}
    for j in range(5):
        sel = (fold != j) & ~v
        fgate[j] = S2.rates(nest_g[j][sel] >= tau['SYS'][j], y[sel])[1]
        cand = np.concatenate([np.unique(p[sel]), [1.0 + 1e-9]])
        tau['T-MATCHF'][j] = float(min(t for t in cand if S2.rates(p[sel] >= t, y[sel])[1] <= fgate[j] + 1e-12))
    pc = np.full(len(y), np.nan); tau['T-CAL'] = {}; platt_w = {}
    for j in range(5):
        trm = (fold != j) & ~v
        w = platt_fit(p[trm], y[trm]); platt_w[j] = w
        pc[fold == j] = platt_pred(w, p[fold == j])
        nst = np.full(len(y), -1.0)
        for i in range(5):
            if i == j:
                continue
            m2 = (fold != j) & (fold != i) & ~v
            nst[fold == i] = platt_pred(platt_fit(p[m2], y[m2]), p[fold == i])
        tau['T-CAL'][j] = choose_sys(nst, v, y, fold != j)
    score['T-CAL'] = pc
    for row in ('SYS', 'T-YOUDEN', 'T-MATCHF', 'T-CAL'):
        G.append('%d,%s,choice,tau_per_fold,%s,,' % (k, row, '/'.join('%.4f' % tau[row][j] for j in range(5))))
    G.append('%d,T-MATCHF,choice,gate_F_train_not_seen_moving_per_fold,%s,,' % (k, '/'.join('%.4f' % fgate[j] for j in range(5))))
    G.append('%d,T-CAL,choice,platt_a_b_per_fold,%s,,' % (k, '/'.join('%.3f:%.3f' % tuple(platt_w[j]) for j in range(5))))
    tvec = {row: np.array([tau[row][f] for f in fold]) for row in tau}
    dec = {row: v | (score[row] >= tvec[row]) for row in score}
    # ---- decision level on not-seen-moving pins (held out), beside
    for row in score:
        m = ~v
        h, f = S2.rates(dec[row][m], y[m])
        G.append('%d,%s,decision_not_seen_moving_all1008,H_F,%.4f,%.4f,' % (k, row, h, f))
    # ---- sampler, K3 shares on video1007
    S = {row: {} for row in STATE_ROWS}
    chk_q, chk_d, chk_idx, chk_sh = 0.0, 0, 0, 0.0
    for s in sorted(its):
        it = its[s]; item = it['item']; truth = dict(np.load(it['sealed']))
        i = np.where(scene == s)[0]
        rs = [rows[a] for a in i]
        d0 = C.prep_item(it, rs, 'A0')
        N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5; w = d0['w']
        chk_q = max(chk_q, float(np.abs(w @ M - p[i]).max()))
        objs = [int(r['object']) for r in rs]
        sel = [a for a, o in enumerate(objs) if (s, o) in vset]
        for row, pat in (('SYS', '/sys/belief3/SYS/p%d/%s_K4.npz'), ('NAIVE', '/sys/naive/p%d/%s_K4.npz')):
            sh = S2.shares(OO + pat % (k, item), truth, floor, 3)
            for a in sel:
                S[row][(s, objs[a])] = sh[objs[a]]
        z = np.load(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item))
        assert [int(o) for o in z['objects']] == objs

        def sampler(dvec):
            mis = (M != dvec[None].astype(bool)).sum(1)
            at = np.where(mis == mis.min())[0]
            return at[SB.sys4(np.ones(len(at)) if w[at].sum() <= 0 else w[at], SB.SEED, item)]
        chk_d += int((z['d'] != dec['SYS'][i].astype(int)).sum())
        idx_sys = sampler(dec['SYS'][i])
        chk_idx += int((idx_sys != z['member_index']).sum())
        for a in sel:
            chk_sh = max(chk_sh, abs(M[idx_sys[:3], a].mean() - S['SYS'][(s, objs[a])]))
        for row in ('T-YOUDEN', 'T-MATCHF', 'T-CAL'):
            idx = sampler(dec[row][i])
            for a in sel:
                S[row][(s, objs[a])] = float(M[idx[:3], a].mean())
    checks.append('%d,max_abs_q_minus_member_weighted_share,%.3g' % (k, chk_q))
    checks.append('%d,SYS_d_from_stored_g_tau_vs_npz_mismatches,%d' % (k, chk_d))
    checks.append('%d,SYS_member_index_rerun_vs_npz_mismatches,%d' % (k, chk_idx))
    checks.append('%d,max_abs_SYS_share_member_matrix_vs_stored,%.3g' % (k, chk_sh))
    # ---- state table + paired differences + bias/resolution
    split = {q: fr[q]['split'] for q in fr}
    summ = {}
    for sub in SUBSETS:
        ks = sorted(q for q in S['SYS'] if sub == 'all' or split[q] == 'undecided')
        recs = sorted({q[0] for q in ks}); ri = {s: a for a, s in enumerate(recs)}
        bidx = np.random.default_rng(0).integers(0, len(recs), size=(BOOT, len(recs)))
        X = {}
        for row in STATE_ROWS:
            A = np.zeros((len(recs), 4))
            for q in ks:
                a = A[ri[q[0]]]
                if fr[q]['outcome'] == 1:
                    a[0] += S[row][q]; a[1] += 1
                else:
                    a[2] += S[row][q]; a[3] += 1
            X[row] = A
            pt, bs = S2.agg(A, None), S2.agg(A, bidx); lo, hi = ci(bs)
            for c, met in enumerate(('H', 'F', 'dprime')):
                G.append('%d,%s,%s_K3_video1007,%s,%.4f,%.4f,%.4f' % (k, row, sub, met, pt[c], lo[c], hi[c]))
            summ[(sub, row)] = (pt, lo, hi)
            if sub == 'all' and row in ('SYS', 'NAIVE'):
                gd = GOLD[(k, row)]
                ok = all(abs(round(float(a_), 4) - b_) < 1e-9 for a_, b_ in zip(pt, gd))
                checks.append('%d,golden_%s,H %.4f F %.4f d %.4f target %.4f %.4f %.4f %s' % (k, row, *pt, *gd, 'equal' if ok else 'DIFFERENT'))
                print(checks[-1], flush=True)
            cp, cb = crit(A.sum(0)), crit(A[bidx].sum(1)); clo, chi = ci(cb)
            BR.append('%d,state,%s,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
                k, row, sub, len(recs), A[:, 1].sum(), A[:, 3].sum(), cp[0], clo[0], chi[0], cp[1], clo[1], chi[1]))
        for row in ('T-YOUDEN', 'T-MATCHF', 'T-CAL'):
            pt = S2.agg(X['SYS'], None) - S2.agg(X[row], None)
            lo, hi = ci(S2.agg(X['SYS'], bidx) - S2.agg(X[row], bidx))
            for c, met in enumerate(('dH', 'dF', 'd_dprime')):
                G.append('%d,SYS - %s,%s_K3_video1007,%s,%.4f,%.4f,%.4f' % (k, row, sub, met, pt[c], lo[c], hi[c]))
            summ[(sub, 'SYS - ' + row)] = (pt, lo, hi)
    # ---- ROC / AUC of g vs p on not-seen-moving pins (all scored pins, cross-fitted g)
    m = np.where(~v)[0]
    recs = sorted(set(scene[m])); ri = {s: a for a, s in enumerate(recs)}
    bidx = np.random.default_rng(0).integers(0, len(recs), size=(BOOT, len(recs)))
    Cn = np.stack([np.bincount(r, minlength=len(recs)) for r in bidx]).astype(float)
    ra = np.array([ri[scene[a]] for a in m])
    au = {}
    for name, sc in (('g', g), ('p', p)):
        Wm, npos, nneg = auc_parts(sc[m], y[m], ra, len(recs))
        au[name] = (Wm.sum() / (npos.sum() * nneg.sum()), ((Cn @ Wm) * Cn).sum(1) / ((Cn @ npos) * (Cn @ nneg)))
        lo, hi = ci(au[name][1])
        G.append('%d,%s,roc_not_seen_moving_all1008,AUC,%.4f,%.4f,%.4f' % (k, name, au[name][0], lo, hi))
        pts = []
        for t in np.round(np.arange(0, 1.0001, 0.05), 2):
            tp, fp = S2.rates(sc[m] >= t, y[m])
            pts.append('%.2f:%.3f:%.3f' % (t, fp, tp))
        G.append('%d,%s,roc_not_seen_moving_all1008,thr:FPR:TPR,%s,,' % (k, name, ' '.join(pts)))
    lo, hi = ci(au['g'][1] - au['p'][1])
    G.append('%d,g - p,roc_not_seen_moving_all1008,dAUC,%.4f,%.4f,%.4f' % (k, au['g'][0] - au['p'][0], lo, hi))
    summ['auc'] = (au['g'][0], au['p'][0], au['g'][0] - au['p'][0], lo, hi)
    # ---- video rows (v2), bias/resolution
    M_ = json.load(open(OO + '/tables/video_rows_manifest.json'))
    vrows = [r for r in M_['rows'] if r['readout'] == 'v2']
    data = {r['name']: SV.load_row(r, k) for r in vrows}
    truth = {q: float(o['outcome']) for q, o in fr.items()}
    kk = set(truth)
    for d in data.values():
        kk &= set(d)
    gold_v = {}
    for line in open(OO + '/tables/video_rows_r2.csv').read().split('\n')[1:]:
        c = line.split(',')
        if len(c) > 16:
            gold_v[(c[1], c[2], c[3])] = tuple(float(x) for x in (c[8], c[11], c[14]))
    for sub in SUBSETS:
        ks = sorted(q for q in kk if sub == 'all' or split[q] == 'undecided')
        recs = sorted({q[0] for q in ks})
        bidx = np.random.default_rng(0).integers(0, len(recs), size=(BOOT, len(recs)))
        for name in VIDEO_ROWS:
            X = SV.per_rec_sums(data[name], truth, ks, recs)[:, :4]
            pt = S2.agg(X, None)
            gd = gold_v[(name, '+%d' % k, 'all' if sub == 'all' else 'undecided')]
            ok = all(abs(round(float(a_), 4) - b_) < 1e-9 for a_, b_ in zip(pt, gd))
            checks.append('%d,golden_video_%s_%s,H %.4f F %.4f d %.4f vs table %.4f %.4f %.4f %s' % (k, name, sub, *pt, *gd, 'equal' if ok else 'DIFFERENT'))
            cp, cb = crit(X.sum(0)), crit(X[bidx].sum(1)); clo, chi = ci(cb)
            BR.append('%d,video_v2,%s,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
                k, name, sub, len(recs), X[:, 1].sum(), X[:, 3].sum(), cp[0], clo[0], chi[0], cp[1], clo[1], chi[1]))
            summ[('br', sub, name)] = (cp, clo, chi)
    LOG[k] = summ


def main():
    for f in (T_GATE, T_BR):
        if os.path.exists(f):
            sys.exit('refusing to overwrite ' + f)
    G = ['point,row,block,metric,value,lo,hi']
    BR = ['point,kind,row,subset,n_rec,n_moved,n_stayed,dprime,d_lo,d_hi,criterion_c,c_lo,c_hi']
    checks, LOG = [], {}
    t0 = time.time()
    for k in POINTS:
        run_point(k, G, BR, LOG, checks)
        print('+%d done %.0fs' % (k, time.time() - t0), flush=True)
    # kill test (card): +0, BASE vs FROZEN_VIDEO
    kt = []
    for sub in SUBSETS:
        b, fz = LOG[0][('br', sub, 'BASE')], LOG[0][('br', sub, 'FROZEN_VIDEO')]
        inc0 = b[1][0] <= 0 <= b[2][0] and fz[1][0] <= 0 <= fz[2][0]
        dov = not (b[2][0] < fz[1][0] or fz[2][0] < b[1][0])
        cov = not (b[2][1] < fz[1][1] or fz[2][1] < b[1][1])
        holds = (inc0 or dov) and not cov
        kt.append('0,killtest,%s,both_dprime_CI_include_0=%s;dprime_CIs_overlap=%s;criterion_CIs_overlap=%s;reading_condition_met=%s'
                  % (sub, inc0, dov, cov, holds))
        print(kt[-1])
    if any('DIFFERENT' in c for c in checks) or os.environ.get('PR6_DRY'):
        print('\n'.join(checks)); print('\n'.join(G)); print('\n'.join(BR))
        sys.exit('golden check failed or dry run: nothing written')
    with open(T_GATE, 'x') as fh:
        fh.write('\n'.join(G) + '\n\n# checks\n' + '\n'.join(checks) + '\n')
    with open(T_BR, 'x') as fh:
        fh.write('\n'.join(BR) + '\n\n# kill test\n' + '\n'.join(kt) + '\n')
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for row in ('T-YOUDEN', 'T-MATCHF', 'T-CAL'):
            d = dict(time=time.strftime('%F %T'), method='PR6-' + row, probe=True, teacher='A0', points=list(POINTS))
            for k in POINTS:
                d['p%d_K3_video1007_H_F_dprime' % k] = [round(float(x), 4) for x in LOG[k][('all', row)][0]]
                pt, lo, hi = LOG[k][('all', 'SYS - ' + row)]
                d['p%d_SYS_minus_row_d_dprime' % k] = [round(float(pt[2]), 4), round(float(lo[2]), 4), round(float(hi[2]), 4)]
            d['source'] = 'code/pr6_gate_threshold.py'
            fh.write(json.dumps(d) + '\n')
    print('\n'.join(G)); print('\n'.join(checks)); print('\n'.join(BR))


if __name__ == '__main__':
    main()
