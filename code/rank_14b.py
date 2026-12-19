"""report/w14b_full_p0_rule.md: rank the +0 rows by a movers-only score (recall of really-moved pins, p >= 0.5; and J's movers-only
Brier) and by the all-pin moved Brier, with VACE-14B (seeds 0-1, all 126 recordings) included. Session B, 2026-12-10.
Pose rows from T2/scores/pins_p0.json (p = predicted moved probability); video rows from T3 (p = share of seeds read moved);
the read-out on real frames from T3/readout_real.json (p = its 0/1 call). Same readable pins for every row (the 1,007 the read-out
can read). Per recording mean over its pins, then mean over recordings; 10,000 bootstrap resamples of recordings (default_rng(0),
the same resamples for all rows) for CIs and P(rank 1). Writes tables/rank_14b_p0.csv and tables/rank_14b_p0_ranks.csv."""
import json
import numpy as np
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
POSE = ['FROZEN', 'CLIM', 'CLIMRANK', 'A0', 'T-PLATT', 'STEPB2M']
VID = {'VIDEO-1.3B_s0-3': 'video_p0', 'VIDEO-1.3B_s0-1': 'video_s01_p0', 'VIDEO-14B_s0-1': 'video14b_full_p0'}
P = json.load(open(OO + '/T2/scores/pins_p0.json'))['pins']
R = json.load(open(OO + '/T3/readout_real.json'))['pins']
truth = {(o['scene'], int(o['object'])): o['outcome'] for o in P if o['method'] == 'FROZEN'}
rows = {m: {} for m in POSE}
for o in P:
    if o['method'] in rows:
        rows[o['method']][(o['scene'], int(o['object']))] = o['p']
for name, f in VID.items():
    rows[name] = {(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1])): v for k, v in json.load(open(OO + '/T3/%s.json' % f))['p'].items()}
rows['READOUT-REAL'] = {(s, int(k)): float(v['moved']) for s, d in R.items() for k, v in d.items()}
keys = sorted(set.intersection(*[set(v) for v in rows.values()]) & set(truth))
scenes = sorted({k[0] for k in keys})
n14 = len({k[0] for k in rows['VIDEO-14B_s0-1']})
print('pins', len(keys), 'recordings', len(scenes), '14B recordings', n14)
SC = {
    'recall_moved (movers-only)': (lambda k: truth[k] == 1, lambda m, k: float(rows[m][k] >= 0.5), 'high'),
    'brier_movers_only': (lambda k: truth[k] == 1, lambda m, k: (rows[m][k] - 1.0) ** 2, 'low'),
    'brier_all_object': (lambda k: True, lambda m, k: (rows[m][k] - truth[k]) ** 2, 'low'),
    'call_rate_on_stayed': (lambda k: truth[k] == 0, lambda m, k: float(rows[m][k] >= 0.5), 'low'),
}
rng = np.random.default_rng(0)
idx = rng.integers(0, len(scenes), size=(10000, len(scenes)))
out = ['score,row,n_rec,n_pins,mean,ci_lo,ci_hi,rank,p_rank1']
ranks = ['score,ranking_by_mean (best first)']
for sname, (sel, f, better) in SC.items():
    ks = [k for k in keys if sel(k)]
    recs = sorted({k[0] for k in ks})
    M = {}
    for m in rows:
        per = {}
        for k in ks:
            per.setdefault(k[0], []).append(f(m, k))
        M[m] = np.array([np.mean(per[s]) if s in per else np.nan for s in scenes])
    names = list(rows)
    mat = np.array([M[m] for m in names])                       # rows x scenes
    bs = np.array([np.nanmean(mat[:, i], axis=1) for i in idx])  # 10000 x rows
    sign = -1 if better == 'high' else 1
    best = np.argmin(sign * bs, axis=1)
    means = np.nanmean(mat, axis=1)
    order = np.argsort(sign * means)
    for r, j in enumerate(order):
        out.append('%s,%s,%d,%d,%.4f,%.4f,%.4f,%d,%.3f' % (sname, names[j], len(recs), len(ks), means[j], np.quantile(bs[:, j], .025),
                                                       np.quantile(bs[:, j], .975), r + 1, np.mean(best == j)))
    ranks.append('%s,%s' % (sname, ' < '.join('%s %.4f' % (names[j], means[j]) for j in order) if better == 'low'
                            else ' > '.join('%s %.4f' % (names[j], means[j]) for j in order)))
# paired comparisons named in the rule (per recording, same resamples)
pair = ['quantity,a,b,n_rec,mean_a,mean_b,diff,lo,hi']
for sname in ('recall_moved (movers-only)', 'call_rate_on_stayed', 'brier_all_object'):
    sel, f, _ = SC[sname]
    ks = [k for k in keys if sel(k)]
    for a_, b_ in (('VIDEO-14B_s0-1', 'VIDEO-1.3B_s0-1'), ('VIDEO-14B_s0-1', 'READOUT-REAL')):
        A, B = {}, {}
        for k in ks:
            A.setdefault(k[0], []).append(f(a_, k)); B.setdefault(k[0], []).append(f(b_, k))
        c = sorted(A); d = np.array([np.mean(A[s]) - np.mean(B[s]) for s in c])
        bs = np.array([d[i].mean() for i in np.random.default_rng(0).integers(0, len(c), size=(10000, len(c)))])
        pair.append('%s,%s,%s,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f' % (sname, a_, b_, len(c), np.mean([np.mean(A[s]) for s in c]),
                    np.mean([np.mean(B[s]) for s in c]), d.mean(), np.quantile(bs, .025), np.quantile(bs, .975)))
open(OO + '/tables/rank_14b_p0_pairs.csv', 'w').write('\n'.join(pair) + '\n')
print('\n'.join(pair))
open(OO + '/tables/rank_14b_p0.csv', 'w').write('\n'.join(out) + '\n')
open(OO + '/tables/rank_14b_p0_ranks.csv', 'w').write('\n'.join(ranks) + '\n')
print('\n'.join(ranks))
