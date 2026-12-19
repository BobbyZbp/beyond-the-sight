"""Paper v1 (2026-12-12): absolute moved-Brier CIs for the 3-seed video rows (plain VACE-1.3B seeds 0-2, LORA-OOV) and the
read-out on real frames, on the pins lora_full.py scores. Same inputs and bootstrap as code/lora_full.py (harness.boot,
10,000, default_rng(0), over recordings). Descriptive only; no decision. Output: tables/v1_video_ci.csv"""
import json, os, sys
import numpy as np
sys.argv = [sys.argv[0]]
from v3 import harness as H
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
NS = 3
def read_p(path):
    d = json.load(open(path)); return {k: v for k, v in d['p'].items() if d['K_per_pin'][k] == NS}
R = json.load(open(OO + '/T3/readout_real.json'))['pins']
real = {(s, int(o)): float(v['moved']) for s, d in R.items() for o, v in d.items()}
out = ['row,point,n_rec,n_pins,brier_moved,ci_lo,ci_hi']
for k in (0, 2, 8):
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
    truth = {(o['scene'], int(o['object'])): float(o['outcome']) for o in P if o['method'] == 'FROZEN'}
    base = {(x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1])): v for x, v in read_p(OO + '/T3/video_s012_p%d.json' % k).items()}
    lora = {}
    for K in range(5):
        for x, v in read_p(OO + '/T3/lora_full_f%d_p%d.json' % (K, k)).items():
            lora[(x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1]))] = v
    keys = sorted(set(lora) & set(base) & set(real) & set(truth))
    for name, src in (('VIDEO-S012', base), ('LORA-OOV', lora), ('READOUT-REAL', real)):
        d = {}
        for q in keys:
            d.setdefault(q[0], []).append((src[q] - truth[q]) ** 2)
        x = np.array([np.mean(v) for _, v in sorted(d.items())]); bs = H.boot(x)
        out.append('%s,%d,%d,%d,%.4f,%.4f,%.4f' % (name, k, len(x), len(keys), x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
open(OO + '/tables/v1_video_ci.csv', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
