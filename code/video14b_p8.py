"""VACE-14B at +8 (rule report/w14b_p8_rule.md, written before any 14B +8 clip). Session B, 2026-12-10.
Same readable survivor pins of the 32 recordings: (a) 14B moved-call rate (mean p over seeds 0-1) vs the read-out on the real frames;
(b) 14B vs VACE-1.3B seeds 0-1. Movers: recall of really-moved pins (p >= 0.5), reported. Paired bootstrap over recordings
(harness.boot, 10,000, default_rng(0)). Inputs T3/video14b_p8.json (e3_curve read of jobs/run_b14/clips14b, seeds 0-1),
T3/video_s01_p8.json, T3/readout_real.json, T2/scores/pins_p8.json. Writes tables/video14b_p8.csv and prints the pre-written wording."""
import json
import numpy as np
from v3 import harness as H
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
V14 = json.load(open(OO + '/T3/video14b_p8.json'))['p']
V13 = json.load(open(OO + '/T3/video_s01_p8.json'))['p']
R = json.load(open(OO + '/T3/readout_real.json'))['pins']
T = {(o['scene'], o['object']): o for o in json.load(open(OO + '/T2/scores/pins_p8.json'))['pins'] if o['method'] == 'FROZEN'}
keys = [k for k in sorted(set(V14) & set(V13)) if k.rsplit('|', 1)[1] in R.get(k.rsplit('|', 1)[0], {})]
tr = lambda k: T[(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1]))]
real = lambda k: float(R[k.rsplit('|', 1)[0]][k.rsplit('|', 1)[1]]['moved'])
def per_rec(ks, f):
    d = {}
    for k in ks:
        d.setdefault(k.rsplit('|', 1)[0], []).append(f(k))
    return {s: float(np.mean(v)) for s, v in d.items()}
def comp(ks, fa, fb):
    A = per_rec(ks, fa); B = per_rec(ks, fb); c = sorted(set(A) & set(B))
    x = np.array([A[s] - B[s] for s in c]); bs = H.boot(x)
    return dict(a=np.mean([A[s] for s in c]), b=np.mean([B[s] for s in c]), d=x.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                n_rec=len(c), n_pins=len(ks), pa=np.mean([fa(k) for k in ks]), pb=np.mean([fb(k) for k in ks]))
sv = [k for k in keys if tr(k)['split'] == 'undecided']
mvr = [k for k in keys if tr(k)['split'] == 'visible' and tr(k)['outcome'] == 1]
out = {
    'a_survivors_14B_vs_REAL': comp(sv, lambda k: V14[k], real),
    'b_survivors_14B_vs_13B': comp(sv, lambda k: V14[k], lambda k: V13[k]),
    'survivors_13B_vs_REAL': comp(sv, lambda k: V13[k], real),
    'movers_recall_14B_vs_REAL': comp(mvr, lambda k: float(V14[k] >= 0.5), real),
    'movers_recall_14B_vs_13B': comp(mvr, lambda k: float(V14[k] >= 0.5), lambda k: float(V13[k] >= 0.5)),
    'all_brier_14B_vs_13B': comp(keys, lambda k: (V14[k] - tr(k)['outcome']) ** 2, lambda k: (V13[k] - tr(k)['outcome']) ** 2),
    'all_brier_14B_vs_REAL': comp(keys, lambda k: (V14[k] - tr(k)['outcome']) ** 2, lambda k: (real(k) - tr(k)['outcome']) ** 2),
}
rows = ['quantity,n_rec,n_pins,mean_a,mean_b,diff,lo,hi,pooled_a,pooled_b']
for q, r in out.items():
    rows.append('%s,%d,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,%.4f,%.4f' % (q, r['n_rec'], r['n_pins'], r['a'], r['b'], r['d'], r['lo'], r['hi'], r['pa'], r['pb']))
open(OO + '/tables/video14b_p8.csv', 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
a, b = out['a_survivors_14B_vs_REAL'], out['b_survivors_14B_vs_13B']
if a['lo'] <= 0 <= a['hi'] and b['hi'] < 0:
    w = 'the +8 excess shrinks with the 14B model'
elif a['lo'] > 0:
    w = 'the +8 excess persists at 14B'
else:
    w = 'inconclusive at 32 recordings'
print('WORDING (pre-written, w14b_p8_rule.md):', w)
