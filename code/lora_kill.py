"""methods/d_lora.md kill test (K1, K2; decision definitions per amendment A4) for the LoRA pilot (held-out fold 0). Written 2026-12-10 05:50 ET before any eval clip.
Reads jobs/run_lora/f0/clips_LORA_f0 with the E3 read-out (e3_curve.py read must have produced T3/lora_f0_p{0,8}.json), compares with the
plain VACE seeds 0-1 (T3/video_s01_p{0,8}.json) on the same pins, and with the read-out on the real frames. Writes
tables/lora_kill_f0.csv and T2/scores/decision_d_pilot.json."""
import json
import os
import numpy as np
from v3 import harness as H
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RUN = OO + '/jobs/run_lora/f0'
HO = open(RUN + '/heldout_dev_recordings.txt').read().split()
TR = open(RUN + '/adapter/train_scenes.txt').read().split()
guard = dict(heldout_in_train=sorted(set(HO) & set(TR)), n_heldout=len(HO))
fin = {p: sum(os.path.exists('%s/clips_LORA_f0/p%d/%s/seed%d/FINISHED' % (RUN, p, s.replace('/', '__'), sd)) for s in HO for sd in (0, 1)) for p in (0, 8)}
guard['finished_clips'] = fin
void = bool(guard['heldout_in_train']) or fin[0] < 2 * len(HO) or fin[8] < 2 * len(HO)
R = json.load(open(OO + '/T3/readout_real.json'))['pins']
L = {p: json.load(open(OO + '/T3/lora_f0_p%d.json' % p))['p'] for p in (0, 8)}
B = {p: json.load(open(OO + '/T3/video_s01_p%d.json' % p))['p'] for p in (0, 8)}
T = {p: {(o['scene'], o['object']): o for o in json.load(open(OO + '/T2/scores/pins_p%d.json' % p))['pins'] if o['method'] == 'FROZEN'} for p in (0, 8)}
def keys(p, sel):
    out = []
    for k in sorted(set(L[p]) & set(B[p])):
        s, o = k.rsplit('|', 1)
        t = T[p].get((s, int(o)))
        if s in HO and t is not None and o in R.get(s, {}) and sel(t):
            out.append(k)
    return out
def rec_means(ks, f):
    d = {}
    for k in ks:
        d.setdefault(k.rsplit('|', 1)[0], []).append(f(k))
    return {s: float(np.mean(v)) for s, v in d.items()}
def paired(ks, fa, fb):
    A = rec_means(ks, fa); Bm = rec_means(ks, fb); c = sorted(set(A) & set(Bm))
    x = np.array([A[s] - Bm[s] for s in c]); bs = H.boot(x)
    return dict(a=float(np.mean([A[s] for s in c])), b=float(np.mean([Bm[s] for s in c])), mean=float(x.mean()),
                lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n_rec=len(c), n_pins=len(ks))
real = lambda k: float(R[k.rsplit('|', 1)[0]][k.rsplit('|', 1)[1]]['moved'])
mv0 = keys(0, lambda t: t['outcome'] == 1)
sv8 = keys(8, lambda t: t['split'] == 'undecided')
K1 = paired(mv0, lambda k: float(L[0][k] >= 0.5), lambda k: float(B[0][k] >= 0.5))
K2 = paired(sv8, lambda k: L[8][k], lambda k: B[8][k])
X = dict(K1_vs_real=paired(mv0, lambda k: float(L[0][k] >= 0.5), real), K2_vs_real=paired(sv8, lambda k: L[8][k], real),
         base_vs_real_p0=paired(mv0, lambda k: float(B[0][k] >= 0.5), real), base_vs_real_p8=paired(sv8, lambda k: B[8][k], real),
         meanp_really_moved_p0=paired(mv0, lambda k: L[0][k], lambda k: B[0][k]),
         stayed_call_p0=paired(keys(0, lambda t: t['outcome'] == 0), lambda k: L[0][k], lambda k: B[0][k]),
         movers_recall_p8=paired(keys(8, lambda t: t['split'] == 'visible' and t['outcome'] == 1), lambda k: float(L[8][k] >= 0.5), lambda k: float(B[8][k] >= 0.5)))
pooled = lambda ks, f: float(np.mean([f(k) for k in ks]))
K1['pooled_lora'] = pooled(mv0, lambda k: float(L[0][k] >= 0.5)); K1['pooled_base'] = pooled(mv0, lambda k: float(B[0][k] >= 0.5))
K1['pooled_diff'] = K1['pooled_lora'] - K1['pooled_base']
K2['pooled_lora'] = pooled(sv8, lambda k: L[8][k]); K2['pooled_base'] = pooled(sv8, lambda k: B[8][k])
K2['pooled_diff'] = K2['pooled_lora'] - K2['pooled_base']
k1 = K1['pooled_diff'] >= 0.15 and K1['lo'] > 0          # A4: threshold on the pooled difference, CI per recording
k2 = K2['pooled_diff'] <= 0.03                          # A4: pooled point estimate
verdict = 'VOID' if void else ('PASS' if (k1 and k2) else 'FAIL')
D = dict(rule='methods/d_lora.md (kill test K1, K2; A1-A3)', verdict=verdict, K1=K1, K2=K2, K1_ok=k1, K2_ok=k2, guard=guard, secondary=X)
json.dump(D, open(OO + '/T2/scores/decision_d_pilot.json', 'w'), indent=1)
rows = ['quantity,a,b,n_rec,n_pins,mean_a,mean_b,diff,lo,hi']
for name, r, a, b in [('K1_recall_really_moved_p0', K1, 'LORA', 'BASE'), ('K2_survivor_moved_call_p8', K2, 'LORA', 'BASE')] + \
        [(k, v, 'LORA' if not k.startswith('base') else 'BASE', 'REAL' if '_vs_real' in k else 'BASE') for k, v in X.items()]:
    rows.append('%s,%s,%s,%d,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f' % (name, a, b, r['n_rec'], r['n_pins'], r['a'], r['b'], r['mean'], r['lo'], r['hi']))
rows.append('K1_pooled,LORA,BASE,,%d,%.4f,%.4f,%+.4f,,' % (len(mv0), K1['pooled_lora'], K1['pooled_base'], K1['pooled_diff']))
rows.append('K2_pooled,LORA,BASE,,%d,%.4f,%.4f,%+.4f,,' % (len(sv8), K2['pooled_lora'], K2['pooled_base'], K2['pooled_diff']))
open(OO + '/tables/lora_kill_f0.csv', 'w').write('\n'.join(rows) + '\n')
print('verdict', verdict, 'guard', guard); print('\n'.join(rows))
