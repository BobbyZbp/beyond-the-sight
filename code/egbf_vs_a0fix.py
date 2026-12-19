"""M5 card: 'EGB-F - A0FIX also reported' (energy score, paired bootstrap over recordings). Session B, 2026-12-10."""
import json
import numpy as np
from v3 import harness as H
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
rows = ['point,row,ref,n_rec,mean_row,mean_ref,diff,lo,hi']
for p in (0, 2, 8):
    J = json.load(open(OO + '/T2/scores/joint_p%d.json' % p))['rows']
    for ref in ('A0FIX', 'A0'):
        if ref not in J:
            rows.append('%d,EGB-F,%s,missing,,,,,' % (p, ref)); continue
        for s in (0, 1, 2):
            e = J.get('EGB-F_s%d' % s)
            S = sorted(set(e) & set(J[ref]))
            d = np.array([e[x]['es'] - J[ref][x]['es'] for x in S]); bs = H.boot(d)
            rows.append('%d,EGB-F_s%d,%s,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f' % (p, s, ref, len(S), np.mean([e[x]['es'] for x in S]),
                        np.mean([J[ref][x]['es'] for x in S]), d.mean(), np.quantile(bs, .025), np.quantile(bs, .975)))
open(OO + '/tables/egbf_es.csv', 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
