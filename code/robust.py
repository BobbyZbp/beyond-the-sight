"""Robustness and calibration views (PART D Dec 10-11 items, run early on CPU). Reads oov2/T2/scores/pins_p<k>.json only.

    python robust.py
Writes tables/robust_*.csv, tables/reliability_*.csv, report/fig3_reliability.png. Every number carries its source file.
1. survivors at +2 as well as +8: FROZEN - row (moved, fell), per-recording means, bootstrap over recordings (harness.boot).
2. bootstrap over layouts: (a) cluster bootstrap over the 5 layout folds (folds_by_layout_177_minimal.json), (b) over layout
   groups = recordings, with the 2 duplicate-layout pairs (00206/00209, 00295/00296) merged into one cluster each.
3. the 2 duplicate-layout pairs dropped (all 4 recordings) and re-read.
4. by frames left (1-2, 3-5, 6+): survivors at +8, real vs predicted move rate (pin means) per row.
5. reliability: pins binned by predicted p (10 equal-width bins), observed rate per bin, per row and point, moved and fell.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
SC = OO + '/T2/scores'
FOLDS = json.load(open('/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'))['fold']
DUP = [('bowling/train/scene_00206', 'bowling/train/scene_00209'), ('bowling/train/scene_00295', 'bowling/train/scene_00296')]


def per_rec(pins, m, key, sub=None, drop=()):
    d = {}
    for o in pins:
        if o['method'] == m and o.get(key) is not None and (sub is None or o['split'] == sub) and o['scene'] not in drop:
            d.setdefault(o['scene'], []).append(o[key])
    return {s: float(np.mean(v)) for s, v in d.items()}


def ci_rec(diff):
    v = np.array(list(diff.values()))
    bs = H.boot(v)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def ci_cluster(diff, cluster):
    """cluster bootstrap: resample clusters with replacement (default_rng(0), 10,000); statistic = mean over recordings"""
    cl = {}
    for s, v in diff.items():
        cl.setdefault(cluster(s), []).append(v)
    keys = sorted(cl)
    sums = np.array([sum(cl[k]) for k in keys]); cnt = np.array([len(cl[k]) for k in keys])
    idx = np.random.default_rng(0).integers(0, len(keys), size=(10000, len(keys)))
    bs = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(sums.sum() / cnt.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(keys)


def diff(pins, a, b, key, sub, drop=()):
    ra, rb = per_rec(pins, a, key, sub, drop), per_rec(pins, b, key, sub, drop)
    return {s: ra[s] - rb[s] for s in sorted(set(ra) & set(rb))}


def main():
    P = {p: json.load(open(SC + '/pins_p%d.json' % p))['pins'] for p in (0, 2, 8)}
    src = 'oov2/T2/scores/pins_p%d.json'
    rows = sorted({o['method'] for o in P[8]})
    egb = [m for m in rows if m.startswith('EGB')]
    # 1 + 2 + 3
    pair = {s: s for s in FOLDS}
    for a, b in DUP:
        pair[b] = a
    L = ['point,subset,target,a,b,variant,mean,ci_lo,ci_hi,n_clusters,source']
    dropped = {s for p_ in DUP for s in p_}
    for p in (2, 8):
        for sub in ('undecided', None):
            for key in ('brier', 'brier_fell'):
                for a, b in [('FROZEN', 'A0'), ('FROZEN', 'STEPB2M')] + [(e, 'A0' if e.startswith('EGB-T') else 'STEPB2M') for e in egb] + \
                            [(e, c) for e in egb for c in ('CLIMRANK', 'FROZEN')]:
                    if a not in rows or b not in rows:
                        continue
                    d = diff(P[p], a, b, key, sub)
                    if not d:
                        continue
                    t = 'moved' if key == 'brier' else 'fell'; sb = sub or 'all'
                    m, lo, hi = ci_rec(d)
                    L.append('%d,%s,%s,%s,%s,recordings,%.4f,%.4f,%.4f,%d,%s' % (p, sb, t, a, b, m, lo, hi, len(d), src % p))
                    m, lo, hi, n = ci_cluster(d, lambda s: FOLDS[s])
                    L.append('%d,%s,%s,%s,%s,cluster_5_layout_folds,%.4f,%.4f,%.4f,%d,%s' % (p, sb, t, a, b, m, lo, hi, n, src % p))
                    m, lo, hi, n = ci_cluster(d, lambda s: pair[s])
                    L.append('%d,%s,%s,%s,%s,cluster_layouts_dup_pairs_merged,%.4f,%.4f,%.4f,%d,%s' % (p, sb, t, a, b, m, lo, hi, n, src % p))
                    d2 = diff(P[p], a, b, key, sub, drop=dropped)
                    m, lo, hi = ci_rec(d2)
                    L.append('%d,%s,%s,%s,%s,dup_pairs_dropped,%.4f,%.4f,%.4f,%d,%s' % (p, sb, t, a, b, m, lo, hi, len(d2), src % p))
    open(OO + '/tables/robust_paired.csv', 'w').write('\n'.join(L) + '\n')
    # 4 frames left
    L = ['point,class,row,n_pins,real_moved,pred_moved,real_fell,pred_fell,source']
    for p in (2, 8):
        for c in ('1-2', '3-5', '6+'):
            for m in rows:
                q = [o for o in P[p] if o['method'] == m and o['split'] == 'undecided' and o['class'] == c]
                if not q:
                    continue
                pf = [o['p_fell'] for o in q if o.get('p_fell') is not None]
                L.append('%d,%s,%s,%d,%.4f,%.4f,%.4f,%s,%s' % (p, c, m, len(q), np.mean([o['outcome'] for o in q]), np.mean([o['p'] for o in q]),
                                                               np.mean([o['fell'] for o in q]), '%.4f' % np.mean(pf) if pf else '', src % p))
    open(OO + '/tables/robust_frames_left_survivors.csv', 'w').write('\n'.join(L) + '\n')
    # 4b frames left, both splits, every point, with pin-mean Brier (Dec 10 per-class analysis)
    L = ['point,split,class,row,n_pins,n_rec,real_moved,pred_moved,brier_moved,real_fell,pred_fell,brier_fell,source']
    for p in (0, 2, 8):
        for sp in ('undecided', 'visible'):
            for c in ('1-2', '3-5', '6+'):
                for m in rows:
                    q = [o for o in P[p] if o['method'] == m and o['split'] == sp and o['class'] == c]
                    if not q:
                        continue
                    pf = [o['p_fell'] for o in q if o.get('p_fell') is not None]
                    bf = [o['brier_fell'] for o in q if o.get('brier_fell') is not None]
                    L.append('%d,%s,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%s,%s,%s' % (
                        p, 'survivors' if sp == 'undecided' else 'movers', c, m, len(q), len({o['scene'] for o in q}),
                        np.mean([o['outcome'] for o in q]), np.mean([o['p'] for o in q]), np.mean([o['brier'] for o in q]),
                        np.mean([o['fell'] for o in q]), '%.4f' % np.mean(pf) if pf else '', '%.4f' % np.mean(bf) if bf else '', src % p))
    open(OO + '/tables/frames_left_by_split.csv', 'w').write('\n'.join(L) + '\n')
    # 5 reliability
    L = ['point,row,target,bin_lo,bin_hi,n_pins,mean_p,observed,source']
    show = [m for m in ('A0', 'STEPB2M', 'T-PLATT', 'L-PLATT', 'EGB-T_s0', 'EGB-L_s0', 'CLIMRANK', 'VIDEO') if m in rows]
    for p in (0, 2, 8):
        for m in show:
            for t, pk, yk in (('moved', 'p', 'outcome'), ('fell', 'p_fell', 'fell')):
                q = [o for o in P[p] if o['method'] == m and o.get(pk) is not None]
                if not q:
                    continue
                pv = np.clip(np.array([o[pk] for o in q], float), 0, 1); yv = np.array([o[yk] for o in q], float)
                b = np.minimum((pv * 10).astype(int), 9)
                for i in range(10):
                    s = b == i
                    if s.any():
                        L.append('%d,%s,%s,%.1f,%.1f,%d,%.4f,%.4f,%s' % (p, m, t, i / 10, (i + 1) / 10, s.sum(), pv[s].mean(), yv[s].mean(), src % p))
    open(OO + '/tables/reliability.csv', 'w').write('\n'.join(L) + '\n')
    # figure 3 (plain style): reliability at +8, moved and fell
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    sty = {'A0': ('k', 'o', '-'), 'STEPB2M': ('k', 's', '--'), 'T-PLATT': ('0.5', '^', ':'), 'EGB-T_s0': ('k', 'D', '-.'),
           'EGB-L_s0': ('0.5', 'v', '-.'), 'CLIMRANK': ('0.6', 'x', ':')}
    rr = [l.split(',') for l in L[1:]]
    for ax, t, lab in zip(axs, ('moved', 'fell'), ('(a) moved', '(b) fell')):
        ax.plot([0, 1], [0, 1], color='0.7', lw=1)
        for m in show:
            if m not in sty:
                continue
            q = [r for r in rr if r[0] == '8' and r[1] == m and r[2] == t and int(r[5]) >= 5]
            if q:
                c, mk, ls = sty[m]
                ax.plot([float(r[6]) for r in q], [float(r[7]) for r in q], color=c, marker=mk, ls=ls, lw=1, ms=4, label=m)
        ax.set_xlabel('predicted probability'); ax.set_ylabel('observed rate'); ax.set_title(lab, loc='left', fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    axs[1].legend(fontsize=7, frameon=False, loc='upper left')
    fig.suptitle('Reliability at +8 (126 TRAIN recordings, all pins; bins with >= 5 pins)', fontsize=9)
    fig.tight_layout(); fig.savefig(OO + '/report/fig3_reliability.png', dpi=150)
    print('robust done; rows', rows)


main()
