"""TEST preparation (MASTER_PLAN §5; TEST/TEST_PLAN_B.md): CLIM and CLIMRANK base rates fitted once on ALL 126 dev recordings
(not cross-fitted), to be applied unchanged to TEST. Session B, 2026-12-10. TRAIN only.
Rebuilds curve.py's per-item quantities (split(): visibly moved / visibly fallen during the look; ranks(): pin rank along the
ball's line, 1..5, 6+) from the same seen/sealed files the dev curve used (deps/stage0_v3/ROLEFIX_CANDIDATE/run_p{k}_piece*),
and first CHECKS that the cross-fitted CLIM/CLIMRANK it computes reproduce every dev per-pin p and p_fell in
T2/scores/pins_p{k}.json (crossfit_folds_179.json), so the all-126 table comes from the same code path.
Writes T2/climrank_all126.json (per point: CLIM and CLIMRANK base rates with counts) and prints its sha256."""
import glob
import hashlib
import json
import os
import numpy as np
from v3 import harness as H
from v3.curve import ranks, split

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE'
V3 = '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0/v3'
cset = json.load(open(RC + '/curve_set_candidate.json'))['sequences']
folds = json.load(open(V3 + '/crossfit_folds_179.json'))['fold']
out = {'what': 'CLIM / CLIMRANK base rates fitted on all 126 dev recordings (not cross-fitted), for TEST only',
       'curve_set_sha256': hashlib.sha256(open(RC + '/curve_set_candidate.json', 'rb').read()).hexdigest(), 'points': {}}
for k in (0, 2, 8):
    L = 3 + k
    base, per = [], {}
    for run in sorted(glob.glob(RC + '/run_p%d_piece*' % k)):
        for it in json.load(open(run + '/seen/index.json'))['items']:
            s = it['scene']
            if it['L'] != L or s not in cset or s in per:
                continue
            truth = dict(np.load(os.path.join(run, 'sealed', s.replace('/', '__') + '.npz')))
            g = dict(np.load(os.path.join(run, 'seen', it['file'])))
            vis, fall = split(g, truth, k)
            rk = ranks(g)
            per[s] = (truth, vis, fall, rk)
    assert set(per) == set(cset), (k, len(per))
    for s, (truth, vis, fall, rk) in per.items():         # clim_base exactly as curve.py: FROZEN-scored pins = role 2, scored rows
        for kk in range(len(truth['role'])):
            if truth['role'][kk] != 2 or not truth['turn_valid'][kk] or not truth['return_valid'][kk]:
                continue
            y, _, t = H.outcome(truth['turn_position'][kk], truth['turn_quaternion'][kk], truth['return_position'][kk],
                                truth['return_quaternion'][kk])
            base.append((s, rk[kk], vis[kk], fall[kk], float(y), float(t > H.TILT_DEG), int(truth['object_ids'][kk])))
    # check: cross-fitted values reproduce the dev pins file
    dev = {(o['method'], o['scene'], int(o['object'])): o for o in json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
           if o['method'] in ('CLIM', 'CLIMRANK')}
    worst, n = 0.0, 0
    for (s, r, v, f, y, fl, obj) in base:
        other = [b for b in base if folds[b[0]] != folds[s]]
        for name, sel in (('CLIM', lambda b: True), ('CLIMRANK', lambda b, r=r: b[1] == r)):
            und = [b[4] for b in other if not b[2] and sel(b)]
            nfv = [b[5] for b in other if not b[3] and sel(b)]
            p = 1.0 if v else (float(np.mean(und)) if und else 0.0)
            pf = 1.0 if f else (float(np.mean(nfv)) if nfv else 0.0)
            o = dev[(name, s, obj)]
            worst = max(worst, abs((p - y) ** 2 - o['brier']), abs((pf - fl) ** 2 - o['brier_fell'])); n += 1
    print('point +%d: %d pins, cross-fitted check against dev pins file: %d values, max |brier diff| %.2e' % (k, len(base), n, worst))
    assert worst < 1e-9, 'rebuild does not reproduce the dev CLIM/CLIMRANK rows'
    tab = {'CLIM': {}, 'CLIMRANK': {}}
    und = [b[4] for b in base if not b[2]]; nfv = [b[5] for b in base if not b[3]]
    tab['CLIM']['all'] = {'p_moved_undecided': float(np.mean(und)), 'n_undecided': len(und),
                          'p_fell_not_visibly_fallen': float(np.mean(nfv)), 'n_not_visibly_fallen': len(nfv)}
    for r in range(1, 7):
        und = [b[4] for b in base if not b[2] and b[1] == r]; nfv = [b[5] for b in base if not b[3] and b[1] == r]
        tab['CLIMRANK'][str(r)] = {'p_moved_undecided': float(np.mean(und)) if und else 0.0, 'n_undecided': len(und),
                                   'p_fell_not_visibly_fallen': float(np.mean(nfv)) if nfv else 0.0, 'n_not_visibly_fallen': len(nfv)}
    out['points'][str(k)] = tab
    print(' CLIM', {kk: round(v, 4) if isinstance(v, float) else v for kk, v in tab['CLIM']['all'].items()})
    print(' CLIMRANK p_moved by rank', {r: round(v['p_moved_undecided'], 4) for r, v in tab['CLIMRANK'].items()})
out['rule'] = ('visible (seen moving during the look) -> p = 1; seen fallen -> p_fell = 1; otherwise the rank (6 = 6+) base rate of '
               'the 126 dev recordings; ranks from v3.curve.ranks on the look frames')
p = OO + '/T2/climrank_all126.json'
json.dump(out, open(p, 'w'), indent=1)
print('wrote', p, 'sha256', hashlib.sha256(open(p, 'rb').read()).hexdigest())
