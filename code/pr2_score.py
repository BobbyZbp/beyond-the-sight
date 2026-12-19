"""PR2 scorer (cards/PR2_probe_physics_bottleneck.md step 4). PROBE; reads TRAIN dev results only; writes tables/pr2_bottleneck.csv.
Conventions of g1_resolution.py: p = weighted share of members in which the object moved (harness.score_item: > 2 cm or tilt
> 45 deg against the truth's turn pose); pin set = the g1 common pin set (LoRA, base, real-frame read-out, truth) restricted to
the probe's recordings; majority call p >= 0.5; pooled H, F; d' = Phi^-1((h+.5)/(n_moved+1)) - Phi^-1((fa+.5)/(n_stayed+1));
per-sample rates (decision C5): H = mean p over moved objects, F = mean p over stayed objects, same correction.
CI: bootstrap over recordings, 10,000, default_rng(0); paired differences V* - V0 on the same resamples.
Ball velocity error of V0 at t_turn: weighted mean member velocity (x, y, scene frame, before the model error) vs the ground-
truth velocity (pr2_run.gt_state; ORACLE), direction (deg) and speed (%).
    python pr2_score.py --point 0 [--out probes/pr2/p0]
"""
import argparse, json, os, sys
import numpy as np
from scipy.stats import norm, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import g1_resolution as G            # noqa: E402
from v3 import harness as H          # noqa: E402

OO = E.OO
VARIANTS = ('V0', 'Va', 'Vb', 'Vc', 'Vd')
NB = 10000


def dp(h, nm, fa, ns):
    return norm.ppf((h + .5) / (nm + 1)) - norm.ppf((fa + .5) / (ns + 1))


def rates(X):
    """X (..., 8): majority hits, n_moved, fa, n_stayed, per-sample sum p moved, n_moved, sum p stayed, n_stayed"""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.stack([X[..., 0] / X[..., 1], X[..., 2] / X[..., 3], dp(X[..., 0], X[..., 1], X[..., 2], X[..., 3]),
                         X[..., 4] / X[..., 5], X[..., 6] / X[..., 7], dp(X[..., 4], X[..., 5], X[..., 6], X[..., 7])], -1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--point', type=int, default=0); ap.add_argument('--out', default=None)
    a = ap.parse_args(); k = a.point
    out = a.out or OO + '/probes/pr2/p%d' % k
    its = E.items_for(k); floor = H.d_floor()
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
    fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
    a0 = {(o['scene'], int(o['object'])): float(o['p']) for o in P if o['method'] == 'A0'}
    fold = {s: int(v) for s, v in json.load(open(G.FOLDS))['fold'].items()}
    lora = {}
    for K in range(5):
        lora.update(G.read_p(OO + '/T3/lora_full_f%d_p%d.json' % (K, k)))
    base = G.read_p(OO + '/T3/video_s012_p%d.json' % k)
    Rr = json.load(open(OO + '/T3/readout_real.json'))['pins']
    real = {(s, int(o)) for s, d in Rr.items() for o in d}
    common = set(lora) & set(base) & real & set(fr)
    rows, recs, chk = {}, [], 0.0
    for s in sorted(its):
        it = its[s]
        if not os.path.exists(out + '/state/%s.npz' % it['item']):     # written last per recording (complete)
            continue
        have = [v for v in VARIANTS if os.path.exists(out + '/%s/%s.npz' % (v, it['item']))]
        recs.append((s, have))
        truth = dict(np.load(it['sealed']))
        for v in have:
            for r in H.score_item(np.load(out + '/%s/%s.npz' % (v, it['item'])), truth, floor):
                q = (s, r['object'])
                if q in common:
                    rows.setdefault(v, {})[q] = (r['p'], fr[q]['outcome'])
                    if v == 'V0':
                        chk = max(chk, abs(r['p'] - a0[q]))
    vs = [v for v in VARIANTS if v in rows and len({q[0] for q in rows[v]}) == len(recs)]
    scenes = [s for s, _ in recs]; ri = {s: i for i, s in enumerate(scenes)}
    X = {}
    for v in vs:
        A = np.zeros((len(scenes), 8))
        for q, (p, y) in rows[v].items():
            c = p >= 0.5; i = ri[q[0]]
            if y == 1:
                A[i, 0] += c; A[i, 1] += 1; A[i, 4] += p; A[i, 5] += 1
            else:
                A[i, 2] += c; A[i, 3] += 1; A[i, 6] += p; A[i, 7] += 1
        X[v] = A
    idx = np.random.default_rng(0).integers(0, len(scenes), size=(NB, len(scenes)))
    ci = lambda b: (np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0))
    L = ['# PR2 probe (PROBE, decision C22): A0 re-run with ground-truth substitutions at t_turn, +%d, %d recordings (dev idx 0,5,..), '
         'pins = g1 common set; V0 p vs stored A0 p (pins_p%d.json) max |diff| = %.2e' % (k, len(scenes), k, chk),
         'variant,n_rec,n_moved,n_stayed,H,H_lo,H_hi,F,F_lo,F_hi,dprime,d_lo,d_hi,ps_H,ps_H_lo,ps_H_hi,ps_F,ps_F_lo,ps_F_hi,ps_dprime,ps_d_lo,ps_d_hi,'
         'dH_vs_V0,lo,hi,dF_vs_V0,lo,hi,d_dprime_vs_V0,lo,hi,ps_dH,lo,hi,ps_dF,lo,hi,ps_d_dprime,lo,hi']
    R0 = rates(X['V0'].sum(0)); B0 = rates(X['V0'][idx].sum(1))
    summ = {}
    for v in vs:
        pt = rates(X[v].sum(0)); bs = rates(X[v][idx].sum(1)); lo, hi = ci(bs)
        dpt = pt - R0; dlo, dhi = ci(bs - B0)
        cells = [v, str(len(scenes)), str(int(X[v][:, 1].sum())), str(int(X[v][:, 3].sum()))]
        for j in range(6):
            cells += ['%.4f' % pt[j], '%.4f' % lo[j], '%.4f' % hi[j]]
        for j in (0, 1, 2, 3, 4, 5):
            cells += ['%+.4f' % dpt[j], '%+.4f' % dlo[j], '%+.4f' % dhi[j]]
        L.append(','.join(cells))
        summ[v] = dict(H=pt[0], F=pt[1], d=pt[2], d_ci=(lo[2], hi[2]), dd=dpt[2], dd_ci=(dlo[2], dhi[2]), psH=pt[3], psF=pt[4], psd=pt[5],
                       psdd=dpt[5], psdd_ci=(dlo[5], dhi[5]))
    # ball velocity error of V0 at t_turn
    L.append('')
    L.append('scene,dir_err_deg,speed_err_pct,gt_speed_mps,est_speed_mps,member_dir_sd_deg,gt_vel_frames,v0_misses,n_pins,'
             'va_misses,vb_misses,vc_misses,mean_pin_pos_err_mm,gt_vel_noise_floor_deg,gt_vel_noise_floor_pct')
    de, se, miss, fl = [], [], [], []
    for s in scenes:
        it = its[s]; z = np.load(out + '/state/%s.npz' % it['item'])
        w = z['weight'] / z['weight'].sum(); V = z['member_ball_vel'][:, :2]; g = z['gt_ball_vel'][:2]
        ve = (w[:, None] * V).sum(0)
        ang = lambda x: np.degrees(np.arctan2(x[..., 1], x[..., 0]))
        d_ = (ang(ve) - ang(g) + 180) % 360 - 180
        dm = (ang(V) - ang(ve) + 180) % 360 - 180
        sd = float(np.sqrt((w * dm ** 2).sum()))
        sp = (np.linalg.norm(ve) / np.linalg.norm(g) - 1) * 100
        mi = {v: sum((p >= 0.5) != (y == 1) for q, (p, y) in rows[v].items() if q[0] == s) for v in vs}
        n = sum(1 for q in rows['V0'] if q[0] == s)
        pe = z['member_pin_pos_err'][:, z['pin_bodies']] if len(z['pin_bodies']) else np.zeros((1, 1))
        pin_mm = float(1000 * (w[:, None] * pe).sum(0).mean())
        tt = np.asarray(z['gt_ball_frames'], float) / 30.0; sdv = 0.00694 / np.sqrt(((tt - tt.mean()) ** 2).sum())   # ball sigma (seen file)
        fl_deg = float(np.degrees(sdv / np.linalg.norm(g))); fl_pct = float(100 * sdv / np.linalg.norm(g)); fl.append((fl_deg, fl_pct))
        de.append(d_); se.append(sp); miss.append(mi['V0'] / max(n, 1))
        L.append('%s,%.2f,%.2f,%.3f,%.3f,%.2f,%s,%d,%d,%s,%s,%s,%.2f,%.2f,%.2f' % (s, d_, sp, np.linalg.norm(g), np.linalg.norm(ve), sd,
                 ' '.join(str(x) for x in z['gt_ball_frames']), mi['V0'], n, mi.get('Va', ''), mi.get('Vb', ''), mi.get('Vc', ''), pin_mm, fl_deg, fl_pct))
    de, se, miss, fl = np.array(de), np.array(se), np.array(miss), np.array(fl)
    r1 = spearmanr(np.abs(de), miss); r2 = spearmanr(np.abs(se), miss)
    L.append('# ball velocity error V0 (weighted mean member vs ground truth): |dir| median %.2f deg, IQR %.2f-%.2f, max %.2f; '
             'speed median %+.1f%%, |speed| median %.1f%%, IQR %.1f-%.1f; Spearman(|dir|, V0 miss share per recording) %.2f (p %.2f), '
             'Spearman(|speed|, miss share) %.2f (p %.2f); ground-truth velocity noise floor (sigma 6.94 mm / sqrt(Sxx)) median %.2f deg, %.1f%%; '
             'recordings with |dir err| > floor %d, |speed err| > floor %d of %d' % (np.median(np.abs(de)), *np.percentile(np.abs(de), [25, 75]), np.abs(de).max(),
                                                         np.median(se), np.median(np.abs(se)), *np.percentile(np.abs(se), [25, 75]),
                                                         r1.correlation, r1.pvalue, r2.correlation, r2.pvalue, np.median(fl[:, 0]), np.median(fl[:, 1]),
                                                         int((np.abs(de) > fl[:, 0]).sum()), int((np.abs(se) > fl[:, 1]).sum()), len(de)))
    os.makedirs(OO + '/tables', exist_ok=True)
    fn = OO + '/tables/pr2_bottleneck.csv' if k == 0 else OO + '/tables/pr2_bottleneck_p%d.csv' % k
    open(fn, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('wrote', fn)
    json.dump({v: {kk: (list(map(float, x)) if isinstance(x, tuple) else float(x)) for kk, x in d.items()} for v, d in summ.items()},
              open(out + '/_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
