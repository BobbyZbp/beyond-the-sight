"""Card PL1 follow-up (PL2): a copy of code/pilot500_score.py for the PILOT750 clips (adapter step00750, run folder
jobs/run_sys/f0/clips_PILOT750, same 23 recordings, GT state pictures, seed 0, +0 / +2). Changes from pilot500_score.py only:
clip folder and row name; v3 BASE / LORA_D seed-0 rows loaded from T3r3/pilot500_<row>_p<k>.json (written by pilot500_score.py
with reread3 on exactly these recordings; not recomputed); PILOT500 calls loaded from T3/pilot500_calls.json and shown as a row;
extra lines "PILOT750-PILOT500": paired differences on the same objects (v1 H, F; v3 gone/altered share on truly-stayed
objects, and the rest beside), same recording resamples as the rows.
--- original header (pilot500_score.py) ---
Card PL1 (role scorer): read the PILOT500 clips (render-LoRA fold 0, step 500, GT state pictures, seed 0, points +0 / +2) with
read-out v1 (the C8 rule's read-out), v2 and v3 beside; comparison rows REAL / BASE seed 0 / LORA_D seed 0 on the same objects.
CPU only, one process. New files only (refuses to overwrite). Run with a clean environment (no RFR_* variables, PYTHONPATH=).

Reading (as sys_infer.py cmd_read / reread2.py): scenes and pins from T3/readout_real.json; reference A = Cam(camera, t_turn);
F = <clip>/readout_frame.png[..., :3]; v1 = readout_rule.read, v2 = readout2.read: moved = not stayed; v3 = readout3.read3 class.
Truth: FROZEN rows of T2/scores/pins_p{k}.json (outcome).
Comparison rows: v1 BASE / LORA_D seed 0 = per_sample[0] of T3r2/golden_v1/{video_s012,lora_full_f0}_p{k}.json (bit-equal to T3);
v2 the same from T3r2/; v3 by reread3.reread(row, k, ['0'], pilot scenes) (written to T3r3/pilot500_<row>_p<k>.json);
REAL v1 = T3/readout_real.json, v2 = T3/readout2_real.json, v3 = reread3 "real" class (read3 on Cam(camera, t_return)).
Rates (decision C1 + C8; C26a (i) for v3): H = share of truly moved objects called moved, F = share of truly stayed objects
called moved; v3 video rows: H3 hit iff MOVED, or GONE_ALTERED and REAL v3 GONE_ALTERED; F3 = stayed not STAYED; v3 REAL:
H = MOVED or GONE_ALTERED, F = not STAYED. d' with +0.5 correction. CIs: bootstrap over recordings, 10,000, default_rng(0) per
read-out x point (shared by the rows); pooled = +0 and +2 objects together, resampling recordings (a recording carries its
objects at both points). No verdict word is written.
    PYTHONPATH= $B/env/rfr/bin/python code/pilot500_score.py
"""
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
CLIPS = Path(OO + '/jobs/run_sys/f0/clips_PILOT750')
ROW = 'PILOT750'
STEP = 'step00750'
POINTS = (0, 2)
B = 10000
OUT = dict(table=OO + '/tables/pilot750.csv', c1=OO + '/T3/pilot750_calls.json', c2=OO + '/T3r2/pilot750_calls.json',
           c3=OO + '/T3r3/pilot750_calls.json')


def main():
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment'
    v3files = {(r, k): Path(OO + '/T3r3/pilot500_%s_p%d.json' % (r, k)) for r in ('BASE', 'LORA_D') for k in POINTS}   # read only
    p500 = {(c['recording'], c['point'], c['object']): c for c in json.load(open(OO + '/T3/pilot500_calls.json'))['calls']}
    # v4 (NOT adopted; addendum): classes from code/pilot_v4_score.py (T3r4), PILOT750, PILOT500 and REAL rows only
    v4 = {}
    for nm in ('pilot500', 'pilot750'):
        for c in json.load(open(OO + '/T3r4/%s_calls.json' % nm))['calls']:
            q = (c['recording'], c['point'], c['object'])
            v4.setdefault(q, {}).update({x: c[x] for x in c if x.endswith('_v4')})
    for f in list(OUT.values()):
        if os.path.exists(f):
            sys.exit('refusing to overwrite ' + str(f))
    from readout_rule import read as read1
    from readout2 import read as read2
    import readout3 as R3
    import reread3
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    rr2 = json.load(open(OO + '/T3/readout2_real.json'))
    calls = {}       # (scene, k, obj) -> dict
    n_clips = {}
    v3num = {}
    v3store = {}
    for k in POINTS:
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        truth = {(o['scene'], int(o['object'])): float(o['outcome']) for o in P if o['method'] == 'FROZEN'}
        fins = sorted(CLIPS.glob('p%d/*/sample0_seed0/FINISHED' % k))
        scenes = [f.parent.parent.name.replace('__', '/') for f in fins]
        n_clips[k] = len(fins)
        need = json.load(open(OO + '/jobs/run_sys/f0_pilot500/needs_PILOT500_p%d.json' % k))
        need_sc = sorted({x.split('|')[0] for v in need.values() for x in v})
        assert len(fins) == 23 and sorted(scenes) == need_sc, ('incomplete pilot', k, len(fins), sorted(set(need_sc) - set(scenes)))
        assert all(s in rr['frames'] and rr['pins'].get(s) for s in scenes), 'scene without frames/pins'
        for fin in fins:   # every clip is the step-750 adapter, seed 0, GT states
            m = json.load(open(fin.parent / 'meta.json'))
            sp = m.get('spec', m)
            assert str(sp.get('lora', '')).rstrip('/').endswith(STEP) and sp.get('seed') == 0 and sp.get('row') == ROW and \
                str(sp.get('state_root', '')).endswith('/sys/states/GT'), (fin, {x: sp.get(x) for x in ('lora', 'seed', 'row', 'state_root')})
        gb1 = {r: json.load(open(OO + '/T3r2/golden_v1/%s_p%d.json' % (r, k))) for r in ('video_s012', 'lora_full_f0')}
        gb2 = {r: json.load(open(OO + '/T3r2/%s_p%d.json' % (r, k))) for r in ('video_s012', 'lora_full_f0')}
        for d in list(gb1.values()) + list(gb2.values()):
            assert d['seeds'] == '0,1,2', d['seeds']
        # v3 comparison rows, seed 0, pilot recordings only: the reread3 outputs written for PILOT500 (same recordings)
        v3rows = {}
        for r in ('BASE', 'LORA_D'):
            o = json.load(open(v3files[(r, k)]))
            assert o['seeds'] == ['0'] and o['recordings'] == 23 and o['point'] == k and o['row'] == r
            v3rows[r] = o
            print('v3 %s p%d recordings %d clips %d objects %d' % (r, k, o['recordings'], o['clips'], len(o['per_sample'])), flush=True)
        for fin, s in zip(fins, scenes):
            fr = rr['frames'][s]
            pins = sorted(int(x) for x in rr['pins'][s]) if s in rr['pins'] else []
            if not pins:
                print('no pins', s); continue
            sd = fin.parent.parent
            for r, sub in (('BASE', 'jobs/run_video/clips'), ('LORA_D', 'jobs/run_lora/f0/clips_LORA_f0')):
                assert (Path(OO) / sub / ('p%d' % k) / sd.name / 'seed0' / 'FINISHED').exists(), (r, s, k)   # per_sample[0] = seed 0
            A = sm.Cam(g.Seq(s), fr['camera'], fr['t_turn'])
            F = np.array(Image.open(fin.parent / 'readout_frame.png'))[..., :3]
            o1, _ = read1(F, A, pins); o2, _ = read2(F, A, pins); o3, reg3 = R3.read3(F, A, pins)
            for ob in pins:
                key = '%s|%d' % (s, ob)
                c = dict(recording=s, point=k, object=ob, truth=truth.get((s, ob)),
                         PILOT750_v1=(int(not o1[ob]['stayed']) if ob in o1 else None),
                         PILOT750_v2=(int(not o2[ob]['stayed']) if ob in o2 else None),
                         PILOT750_v3=(o3[ob]['cls'] if ob in o3 else None),
                         REAL_v1=(int(rr['pins'][s][str(ob)]['moved']) if rr['pins'][s][str(ob)].get('moved') is not None else None),
                         REAL_v2=(int(rr2['pins'].get(s, {}).get(str(ob), {}).get('moved')) if rr2['pins'].get(s, {}).get(str(ob), {}).get('moved') is not None else None),
                         REAL_v3=v3rows['BASE']['real'].get(key))
                for r, fn in (('BASE', 'video_s012'), ('LORA_D', 'lora_full_f0')):
                    for v, gb in (('_v1', gb1), ('_v2', gb2)):
                        ok = key in gb[fn]['per_sample'] and gb[fn]['K_per_pin'][key] == 3   # index 0 = seed 0 only if K = 3
                        c[r + v] = gb[fn]['per_sample'][key][0] if ok else None
                        if key in gb[fn]['per_sample'] and not ok:
                            print('K < 3, call dropped:', r, v, key, k)
                    c[r + '_v3'] = v3rows[r]['per_sample'][key][0] if key in v3rows[r]['per_sample'] else None
                assert v3rows['LORA_D']['real'].get(key) == c['REAL_v3']
                for x in ('PILOT750_v4', 'PILOT500_v4', 'REAL_v4'):
                    c[x] = v4.get((s, k, ob), {}).get(x)
                o5 = p500.get((s, k, ob), {})
                for v in ('v1', 'v2', 'v3'):
                    c['PILOT500_' + v] = o5.get('PILOT500_' + v)
                for x in ('truth', 'REAL_v1', 'REAL_v2', 'REAL_v3', 'BASE_v1', 'LORA_D_v1', 'BASE_v3', 'LORA_D_v3'):
                    assert not o5 or o5[x] == c[x], ('differs from pilot500_calls', x, s, k, ob)
                if ob in o3:
                    v3num[(s, k, ob)] = dict(numbers=[float(o3[ob][n]) for n in reread3.NUM], shift=[int(x) for x in reg3['shift']])
                calls[(s, k, ob)] = c
        print('p%d clips %d recordings %d objects %d' % (k, len(fins), len(set(scenes)), sum(1 for q in calls if q[1] == k)), flush=True)

    # common object set per point: truth and every row under every read-out
    rows = ('PILOT750', 'PILOT500', 'REAL', 'BASE', 'LORA_D')
    # object set per read-out (as score_video.py): truth and every row of that read-out (v3 also needs REAL_v3 for H3)
    rows_of = {'v1': rows, 'v2': rows, 'v3': rows, 'v4': ('PILOT750', 'PILOT500', 'REAL')}
    fullv = {v: {q: c for q, c in calls.items() if c['truth'] is not None and all(c['%s_%s' % (r, v)] is not None for r in rows_of[v])}
             for v in ('v1', 'v2', 'v3', 'v4')}
    full = {q: c for q, c in calls.items() if all(q in fullv[v] for v in fullv)}
    for k in POINTS:
        for v in fullv:
            lost = [q for q in calls if q[1] == k and q not in fullv[v]]
            print('p%d %s objects read %d, set %d, lost %s' % (k, v, sum(1 for q in calls if q[1] == k), sum(1 for q in fullv[v] if q[1] == k), lost))
    print('object sets equal across read-outs:', set(fullv['v1']) == set(fullv['v2']) == set(fullv['v3']) == set(fullv['v4']))

    def outcome(c, r, v):
        """(called-as-hit-or-false-alarm 0/1, gone/altered 0/1 or None)."""
        x = c['%s_%s' % (r, v)]
        if v not in ('v3', 'v4'):
            return float(x), None
        gone = float(x == 'GONE_ALTERED')
        if r == 'REAL':
            return float(x != 'STAYED'), gone
        if c['truth'] == 1:
            return float(x == 'MOVED' or (x == 'GONE_ALTERED' and c['REAL_' + v] == 'GONE_ALTERED')), gone
        return float(x != 'STAYED'), gone

    def dp(sm_, nm, sf, ns):
        return norm.ppf((sm_ + .5) / (nm + 1)) - norm.ppf((sf + .5) / (ns + 1))

    def pct(v):
        v = v[np.isfinite(v)]
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)

    head = ['readout', 'row', 'point', 'n_rec', 'n_obj', 'n_moved', 'n_stayed', 'H', 'H_lo', 'H_hi', 'F', 'F_lo', 'F_hi',
            'dprime', 'd_lo', 'd_hi', 'gone_share_stayed', 'gone_share_moved', 'rule_H>=0.55', 'rule_F<=0.25']
    lines = [','.join(head)]

    def f4(x):
        return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else ('%.4f' % x if isinstance(x, float) else str(x))

    summary = {}
    three = ('v3', 'v4')
    for v in ('v1', 'v2', 'v3', 'v4'):
        for pt in ('+0', '+2', 'pooled'):
            ks = sorted(q for q in fullv[v] if pt == 'pooled' or q[1] == int(pt[1]))
            recs = sorted({q[0] for q in ks}); ix = {s: i for i, s in enumerate(recs)}
            idx = np.random.default_rng(0).integers(0, len(recs), size=(B, len(recs)))
            stats = {}
            for r in rows_of[v]:
                X = np.zeros((len(recs), 6))   # hits, n moved, fa, n stayed, gone on stayed, gone on moved
                for q in ks:
                    c = fullv[v][q]; y, gone = outcome(c, r, v); row_ = X[ix[q[0]]]
                    if c['truth'] == 1:
                        row_[0] += y; row_[1] += 1; row_[5] += gone or 0
                    else:
                        row_[2] += y; row_[3] += 1; row_[4] += gone or 0
                T = X.sum(0); S = X[idx].sum(1)
                H, Fr, d = T[0] / T[1], T[2] / T[3], dp(T[0], T[1], T[2], T[3])
                with np.errstate(invalid='ignore', divide='ignore'):
                    Hb = np.where(S[:, 1] > 0, S[:, 0] / S[:, 1], np.nan); Fb = np.where(S[:, 3] > 0, S[:, 2] / S[:, 3], np.nan)
                db = dp(S[:, 0], S[:, 1], S[:, 2], S[:, 3])
                g_s = T[4] / T[3] if v in three else None; g_m = T[5] / T[1] if v in three else None
                ruleH = ('met' if H >= 0.55 else 'not met') if (r in ('PILOT750', 'PILOT500') and v in ('v1', 'v4')) else ''
                ruleF = ('met' if Fr <= 0.25 else 'not met') if (r in ('PILOT750', 'PILOT500') and v in ('v1', 'v4')) else ''
                out = [v, r, pt, len(recs), len(ks), int(T[1]), int(T[3]), float(H), *pct(Hb), float(Fr), *pct(Fb), float(d), *pct(db),
                       g_s, g_m, ruleH, ruleF]
                lines.append(','.join(f4(x) for x in out))
                summary[(v, r, pt)] = out
                print(','.join(f4(x) for x in out), flush=True)
                with np.errstate(invalid='ignore', divide='ignore'):
                    pe = dict(H=H, F=Fr, d=d, gs=T[4] / T[3], gm=T[5] / T[1])
                    bs = dict(H=Hb, F=Fb, d=db, gs=np.where(S[:, 3] > 0, S[:, 4] / S[:, 3], np.nan),
                              gm=np.where(S[:, 1] > 0, S[:, 5] / S[:, 1], np.nan))
                stats[r] = (pe, bs)
            # paired difference PILOT750 - PILOT500 on the same objects, same resamples (gone shares only for v3)
            a, b = stats['PILOT750'], stats['PILOT500']
            dif = {x: (float(a[0][x] - b[0][x]), *pct(a[1][x] - b[1][x])) for x in a[0]}
            out = [v, 'PILOT750-PILOT500', pt, len(recs), len(ks), '', '', *dif['H'], *dif['F'], *dif['d'],
                   dif['gs'][0] if v in three else None, dif['gm'][0] if v in three else None, '', '']
            lines.append(','.join(f4(x) for x in out))
            print(','.join(f4(x) for x in out), flush=True)
            if v in three:
                gl = [v, 'PILOT750-PILOT500_gone_CI', pt, len(recs), len(ks), '', '', None, None, None, None, None, None, None, None, None,
                      '%.4f [%.4f; %.4f]' % dif['gs'], '%.4f [%.4f; %.4f]' % dif['gm'], '', '']
                lines.append(','.join(f4(x) for x in gl))
                print(','.join(f4(x) for x in gl), flush=True)
    with open(OUT['table'], 'x') as f:
        f.write('\n'.join(lines) + '\n')
    recs_ = [dict(in_set_v1=(q in fullv['v1']), in_set_v2=(q in fullv['v2']), in_set_v3=(q in fullv['v3']),
                  **{kk: x for kk, x in c.items() if not kk.endswith('_v4')})      # v4 calls live in T3r4/pilot{500,750}_calls.json
             for q, c in sorted(calls.items())]
    meta = dict(card='PL1 follow-up (PL2), PILOT750',clips=str(CLIPS), clips_per_point={str(k): n_clips[k] for k in POINTS}, truth='T2/scores/pins_p{k}.json FROZEN outcome',
                note='calls 0/1 = called moved (v1, v2); v3 class; BASE/LORA_D seed 0; REAL = real return frame')
    with open(OUT['c1'], 'x') as f:
        json.dump(dict(meta, readout='v1 (v2, v3 beside)', calls=recs_), f)
    with open(OUT['c2'], 'x') as f:
        json.dump(dict(meta, readout='v2', calls=[{kk: c[kk] for kk in c if not kk.endswith(('_v1', '_v3'))} for c in recs_]), f)
    with open(OUT['c3'], 'x') as f:
        json.dump(dict(meta, readout='v3', thresholds=R3.THRESH, numbers_fields=list(reread3.NUM),
                       calls=[dict({kk: c[kk] for kk in c if not kk.endswith(('_v1', '_v2'))},
                                   PILOT750_v3_numbers=v3num.get((c['recording'], c['point'], c['object']))) for c in recs_]), f)
    print('wrote', ', '.join(OUT.values()))


if __name__ == '__main__':
    main()
