"""STACK at +0 by layout fold (report Section 5, M4 paragraph): mean energy score per held-out fold for A0, each single teacher
variant and STACK_s0, and the mixture each held-out fold was given by the selection on the other four folds.
Reads T2/scores/joint_p0.json (per-recording energy scores), T2/stack/select_p0.json (choices) and the layout-fold map.
Writes tables/stack_p0_by_fold.csv. Descriptive only (no decision role; M4's verdict is in decision.md).
  python code/stack_folds.py
"""
import json
import numpy as np

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
fold = json.load(open(FOLDS))['fold']
J = json.load(open(OO + '/T2/scores/joint_p0.json'))['rows']
sel = json.load(open(OO + '/T2/stack/select_p0.json'))['choice']
rows = ['A0', 'A0FIX', 'A0N4000', 'A0FPS16', 'A0FPS20', 'STACK_s0']
out = ['heldout_fold,n_rec,' + ','.join('es_' + r for r in rows) + ',stack_minus_a0,mixture_given_to_fold,source']
for K in range(5):
    S = sorted(s for s in J['A0'] if fold.get(s) == K)
    es = {r: np.mean([J[r][s]['es'] for s in S]) if r in J else float('nan') for r in rows}
    mix = '+'.join('%s:%.2f' % (k, v) for k, v in sel[str(K)]['alpha'].items() if v)
    out.append('%d,%d,%s,%+.4f,%s,T2/scores/joint_p0.json + T2/stack/select_p0.json' % (
        K, len(S), ','.join('%.4f' % es[r] for r in rows), es['STACK_s0'] - es['A0'], mix))
open(OO + '/tables/stack_p0_by_fold.csv', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
