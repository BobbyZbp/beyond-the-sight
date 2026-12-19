"""VIDEO-K8 at +8 (session B; DESCRIPTIVE ONLY: written after score.py's VIDEO-K8 pairs at +8 were seen, no wording rule): the
same quantities as report/video_k8_p0_rule.md, at +8, for all pins and for survivors (F1's +8 quantity). Same read-out, same readable pins, F1's recall definition (p >= 0.5, pooled over really-moved pins) plus per-recording
paired bootstrap (10,000, default_rng(0)). Session B, 2026-12-10. Writes tables/video_k8_p8.csv."""
import json
import numpy as np
from v3 import harness as H
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
R = json.load(open(OO + '/T3/readout_real.json'))['pins']
truth = {(o['scene'], o['object']): o for o in json.load(open(OO + '/T2/scores/pins_p8.json'))['pins'] if o['method'] == 'FROZEN'}
V = {n: json.load(open(OO + '/T3/%s.json' % f))['p'] for n, f in (('S0-7', 'video_k8_p8'), ('S0-3', 'video_p8'), ('S4-7', 'video_s47_p8'))}
keys = []
for k in sorted(set.intersection(*[set(v) for v in V.values()])):
    s, o = k.rsplit('|', 1)
    if o in R.get(s, {}) and (s, int(o)) in truth:
        keys.append(k)
V['REAL'] = {k: float(R[k.rsplit('|', 1)[0]][k.rsplit('|', 1)[1]]['moved']) for k in keys}
out = lambda k: truth[(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1]))]['outcome']
split = lambda k: truth[(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1]))]['split']
mv = [k for k in keys if out(k) == 1]; st = [k for k in keys if out(k) == 0]
sv = [k for k in keys if split(k) == 'undecided']
def per_rec(ks, f):
    d = {}
    for k in ks:
        d.setdefault(k.rsplit('|', 1)[0], []).append(f(k))
    return {s: float(np.mean(v)) for s, v in d.items()}
def ci(x):
    x = np.asarray(x, float); bs = H.boot(x); return x.mean(), np.quantile(bs, .025), np.quantile(bs, .975)
rows = ['quantity,row_a,row_b,n_pins,n_rec,pooled_a,pooled_b,diff_per_rec,lo,hi']
for q, ks, f in (('recall_really_moved', mv, lambda r: (lambda k: float(V[r][k] >= 0.5))),
                 ('call_rate_on_stayed', st, lambda r: (lambda k: float(V[r][k] >= 0.5))),
                 ('meanp_on_really_moved', mv, lambda r: (lambda k: V[r][k])),
                 ('brier_moved_all', keys, lambda r: (lambda k: (V[r][k] - out(k)) ** 2)),
                 ('survivor_meanp', sv, lambda r: (lambda k: V[r][k])),
                 ('survivor_call_rate_on_stayed', [k for k in sv if out(k) == 0], lambda r: (lambda k: V[r][k]))):
    for a, b in (('S0-7', 'S0-3'), ('S0-7', 'REAL'), ('S4-7', 'S0-3'), ('S0-3', 'REAL')):
        A = per_rec(ks, f(a)); B = per_rec(ks, f(b)); c = sorted(set(A) & set(B))
        m, lo, hi = ci([A[s] - B[s] for s in c])
        rows.append('%s,%s,%s,%d,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f' % (q, a, b, len(ks), len(c), np.mean([f(a)(k) for k in ks]),
                                                                np.mean([f(b)(k) for k in ks]), m, lo, hi))
open(OO + '/tables/video_k8_p8.csv', 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
