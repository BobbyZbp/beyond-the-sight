"""PL2 addendum (role scorer): read PILOT500 and PILOT750 clips with the frozen read-out v4 (code/readout4.py, NOT adopted; shown
beside). Same objects as code/pilot500_score.py / pilot750_score.py (T3/readout_real.json pins of the 23 recordings, +0 and +2).
Per object: v4 class of the generated return frame (readout_frame.png) and, by the same code, of the REAL return frame
Cam(camera, t_return) (as code/reread4.py). Reference A = Cam(camera, t_turn). CPU only, one process, new files only.
Scoring C26a (i): F3 = share of truly-stayed objects not STAYED; H3 = truly-moved objects MOVED, or GONE_ALTERED with REAL
GONE_ALTERED; REAL row: H = not STAYED on moved, F = not STAYED on stayed; gone/altered shares on stayed and moved; d' (+0.5);
recording bootstrap 10,000, default_rng(0) per point (pooled: recordings carry their objects at both points). Thresholds on
PILOT rows H3 >= .55, F3 <= .25 as "met" / "not met" (decision C33 d). No verdict word.
Writes T3r4/pilot500_calls.json, T3r4/pilot750_calls.json, tables/pilot500_v4.csv (PILOT750 v4 rows go into tables/pilot750.csv
through code/pilot750_score.py, which loads T3r4/pilot750_calls.json).
    PYTHONPATH= $B/env/rfr/bin/python code/pilot_v4_score.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import norm

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
E3R = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout'
SRC = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src'
sys.path.insert(0, OO + '/code'); sys.path.insert(1, E3R); sys.path.insert(2, SRC)
PILOTS = {'PILOT500': Path(OO + '/jobs/run_sys/f0_pilot500/clips_PILOT500'), 'PILOT750': Path(OO + '/jobs/run_sys/f0/clips_PILOT750')}
POINTS = (0, 2)
B = 10000
SHA = '5e8782b5'
OUT = dict(PILOT500=OO + '/T3r4/pilot500_calls.json', PILOT750=OO + '/T3r4/pilot750_calls.json', table=OO + '/tables/pilot500_v4.csv')
HEAD = ['readout', 'row', 'point', 'n_rec', 'n_obj', 'n_moved', 'n_stayed', 'H', 'H_lo', 'H_hi', 'F', 'F_lo', 'F_hi',
        'dprime', 'd_lo', 'd_hi', 'gone_share_stayed', 'gone_share_moved', 'rule_H>=0.55', 'rule_F<=0.25']


def outcome4(cls, real, truth, is_real):
    gone = float(cls == 'GONE_ALTERED')
    if is_real or truth != 1:
        return float(cls != 'STAYED'), gone
    return float(cls == 'MOVED' or (cls == 'GONE_ALTERED' and real == 'GONE_ALTERED')), gone


def f4(x):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else ('%.4f' % x if isinstance(x, float) else str(x))


def pct(v):
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def dp(a, nm, b, ns):
    return norm.ppf((a + .5) / (nm + 1)) - norm.ppf((b + .5) / (ns + 1))


def score_rows(calls, rows, readout='v4', rule_rows=()):
    """calls: list of dicts with recording, point, truth, <row>_v4, REAL_v4. -> csv lines (no header)."""
    lines = []
    for pt in ('+0', '+2', 'pooled'):
        ks = [c for c in calls if pt == 'pooled' or c['point'] == int(pt[1])]
        recs = sorted({c['recording'] for c in ks}); ix = {s: i for i, s in enumerate(recs)}
        idx = np.random.default_rng(0).integers(0, len(recs), size=(B, len(recs)))
        for r in rows:
            X = np.zeros((len(recs), 6))
            for c in ks:
                y, gone = outcome4(c[r + '_v4'], c['REAL_v4'], c['truth'], r == 'REAL'); row_ = X[ix[c['recording']]]
                if c['truth'] == 1:
                    row_[0] += y; row_[1] += 1; row_[5] += gone
                else:
                    row_[2] += y; row_[3] += 1; row_[4] += gone
            T = X.sum(0); S = X[idx].sum(1)
            H, Fr = T[0] / T[1], T[2] / T[3]
            with np.errstate(invalid='ignore', divide='ignore'):
                Hb = np.where(S[:, 1] > 0, S[:, 0] / S[:, 1], np.nan); Fb = np.where(S[:, 3] > 0, S[:, 2] / S[:, 3], np.nan)
            rH = ('met' if H >= 0.55 else 'not met') if r in rule_rows else ''
            rF = ('met' if Fr <= 0.25 else 'not met') if r in rule_rows else ''
            out = [readout, r, pt, len(recs), len(ks), int(T[1]), int(T[3]), float(H), *pct(Hb), float(Fr), *pct(Fb),
                   float(dp(T[0], T[1], T[2], T[3])), *pct(dp(S[:, 0], S[:, 1], S[:, 2], S[:, 3])),
                   float(T[4] / T[3]), float(T[5] / T[1]), rH, rF]
            lines.append(','.join(f4(x) for x in out))
    return lines


def main():
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment'
    assert hashlib.sha256(open(OO + '/code/readout4.py', 'rb').read()).hexdigest().startswith(SHA), 'readout4.py changed'
    for f in OUT.values():
        if os.path.exists(f):
            sys.exit('refusing to overwrite ' + f)
    import readout4 as R4
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    ref = {(c['recording'], c['point'], c['object']): c for c in json.load(open(OO + '/T3/pilot500_calls.json'))['calls']}
    cams, real = {}, {}
    res = {}
    for name, clips in PILOTS.items():
        calls = []
        for k in POINTS:
            fins = sorted(clips.glob('p%d/*/sample0_seed0/FINISHED' % k))
            scenes = [f.parent.parent.name.replace('__', '/') for f in fins]
            assert len(fins) == 23 and sorted(scenes) == sorted({q[0] for q in ref if q[1] == k}), ('incomplete', name, k, len(fins))
            for fin, s in zip(fins, scenes):
                fr = rr['frames'][s]; pins = sorted(int(x) for x in rr['pins'][s])
                if s not in cams:
                    seq = g.Seq(s); cams[s] = sm.Cam(seq, fr['camera'], fr['t_turn'])
                    o_r, reg_r = R4.read4(sm.Cam(seq, fr['camera'], fr['t_return']).rgb, cams[s], pins)
                    real[s] = (o_r, [int(x) for x in reg_r['shift']])
                F = np.array(Image.open(fin.parent / 'readout_frame.png'))[..., :3]
                o, reg = R4.read4(F, cams[s], pins)
                for ob in pins:
                    q = (s, k, ob)
                    if q not in ref or ob not in o or ob not in real[s][0]:
                        print('object not scored:', name, q, q in ref, ob in o, ob in real[s][0]); continue
                    calls.append(dict(recording=s, point=k, object=ob, truth=ref[q]['truth'],
                                      **{name + '_v4': o[ob]['cls'], 'REAL_v4': real[s][0][ob]['cls']},
                                      numbers=[float(o[ob][n]) for n in ('s0', 's_best', 'disp', 'new', 'tab', 'dn', 'dxw_top', 's0_top', 'occ0')],
                                      real_numbers=[float(real[s][0][ob][n]) for n in ('s0', 's_best', 'disp', 'new', 'tab', 'dn', 'dxw_top', 's0_top', 'occ0')],
                                      shift=[int(x) for x in reg['shift']], real_shift=real[s][1]))
            print(name, 'p%d clips %d objects %d' % (k, len(fins), sum(1 for c in calls if c['point'] == k)), flush=True)
        res[name] = calls
    lines = [','.join(HEAD)] + score_rows(res['PILOT500'], ('PILOT500', 'REAL'), rule_rows=('PILOT500',))
    for l in lines:
        print(l)
    Path(OO + '/T3r4').mkdir(exist_ok=True)
    for name, calls in res.items():
        with open(OUT[name], 'x') as f:
            json.dump(dict(readout='v4 (NOT adopted)', readout4_sha256=SHA, thresholds=R4.THRESH, clips=str(PILOTS[name]),
                           numbers_fields=['s0', 's_best', 'disp', 'new', 'tab', 'dn', 'dxw_top', 's0_top', 'occ0'],
                           truth='T2/scores/pins_p{k}.json FROZEN outcome (as T3/pilot500_calls.json)', calls=calls), f)
    with open(OUT['table'], 'x') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', ', '.join(OUT.values()))


if __name__ == '__main__':
    main()
