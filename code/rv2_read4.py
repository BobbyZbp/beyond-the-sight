"""PR9b (decision.md C40 / C40b): read the RV2 refinement clips with the frozen read-out v4, exactly as code/pilot_v4_score.py
reads the pilot clips (its scoring functions are imported, not copied). New file; reread4.py / readout4.py / pilot_v4_score.py
unchanged. CPU only, one process, clean environment (no RFR_* variables), refuses to overwrite.

Per row RV2_s0X (clips jobs/run_rv2/f0/clips_RV2_s0X/p{0,2}/<scene>/sample0_seed0/readout_frame.png, 23 recordings per point):
v4 class of the generated return frame and, by the same code, of the REAL return frame Cam(camera, t_return); reference
A = Cam(camera, t_turn); objects = T3/readout_real.json pins; truth = T3/pilot500_calls.json (FROZEN outcome), as pilot_v4_score.
Scoring C26a (i) (pilot_v4_score.outcome4 / score_rows): H3, F3, d', gone/altered shares on stayed and moved, recording bootstrap
10,000, default_rng(0) per point (+0, +2, pooled). Extra columns for C40 (c) rule (1), v4 half only: dH_vs_real, dF_vs_real =
row minus REAL on the same objects, and band_H / band_F = "within .05" or "outside .05" (no verdict: the blind-audit half of the
rule is not here).
    PYTHONPATH= $B/env/rfr/bin/python code/rv2_read4.py [--rows RV2_s05,RV2_s03,RV2_s02,RV2_s01,RV2_s07]
          -> T3r4/rv2_s0X_calls.json per row, tables/rv2_probe.csv
    ... --clips-root DIR --rows NAME --tag-dir DIR        (check mode: any sys_infer-layout clips, e.g. PILOT750, written to DIR)
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
sys.path.insert(0, OO + '/code')
import pilot_v4_score as PV   # noqa: E402  (frozen; outcome4, score_rows, HEAD, SHA, paths)

RUN = OO + '/jobs/run_rv2/f0'
ROWS = ['RV2_s05', 'RV2_s03', 'RV2_s02', 'RV2_s01', 'RV2_s07']
FIELDS = ['s0', 's_best', 'disp', 'new', 'tab', 'dn', 'dxw_top', 's0_top', 'occ0']


def read_row(name, clips, rr, ref, cams, real, R4, g, sm, partial):
    calls, n_clips = [], {}
    for k in PV.POINTS:
        fins = sorted(clips.glob('p%d/*/sample0_seed0/FINISHED' % k))
        scenes = [f.parent.parent.name.replace('__', '/') for f in fins]
        want = sorted({q[0] for q in ref if q[1] == k})
        if not partial:
            assert len(fins) == 23 and sorted(scenes) == want, ('incomplete', name, k, len(fins))
        n_clips[k] = len(fins)
        for fin, s in zip(fins, scenes):
            fr = rr['frames'][s]; pins = sorted(int(x) for x in rr['pins'][s])
            if s not in cams:
                seq = g.Seq(s); cams[s] = sm.Cam(seq, fr['camera'], fr['t_turn'])
                o_r, reg_r = R4.read4(sm.Cam(seq, fr['camera'], fr['t_return']).rgb, cams[s], pins)
                real[s] = (o_r, [int(x) for x in reg_r['shift']])
            mp = fin.parent / 'meta.json'
            if mp.exists() and 'demo_state' in json.load(open(mp)):
                raise RuntimeError('refused: %s is a demo preview clip (never scored)' % fin.parent)
            F = np.array(Image.open(fin.parent / 'readout_frame.png'))[..., :3]
            if F.shape != (480, 640, 3):
                raise ValueError('%s: read-out frame %s' % (fin.parent, F.shape))
            o, reg = R4.read4(F, cams[s], pins)
            for ob in pins:
                q = (s, k, ob)
                if q not in ref or ob not in o or ob not in real[s][0]:
                    print('object not scored:', name, q, q in ref, ob in o, ob in real[s][0]); continue
                calls.append(dict(recording=s, point=k, object=ob, truth=ref[q]['truth'],
                                  **{name + '_v4': o[ob]['cls'], 'REAL_v4': real[s][0][ob]['cls']},
                                  numbers=[float(o[ob][n]) for n in FIELDS], real_numbers=[float(real[s][0][ob][n]) for n in FIELDS],
                                  shift=[int(x) for x in reg['shift']], real_shift=real[s][1]))
        print(name, 'p%d clips %d objects %d' % (k, len(fins), sum(1 for c in calls if c['point'] == k)), flush=True)
    return calls, n_clips


def table(res):
    head = PV.HEAD[:-2] + ['dH_vs_real', 'dF_vs_real', 'band_H', 'band_F']
    lines = [','.join(head)]
    for name, calls in res.items():
        ls = PV.score_rows(calls, (name, 'REAL'))
        for i in range(0, len(ls), 2):
            a, r = ls[i].split(','), ls[i + 1].split(',')
            fl = lambda x: float(x) if x not in ('', 'nan') else float('nan')
            dH = fl(a[7]) - fl(r[7]); dF = fl(a[10]) - fl(r[10])
            band = lambda d: '' if not np.isfinite(d) else ('within .05' if abs(d) <= 0.05 else 'outside .05')
            lines.append(','.join(a[:-2] + [PV.f4(dH), PV.f4(dF), band(dH), band(dF)]))
            lines.append(','.join(r[:-2] + ['', '', '', '']))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default=','.join(ROWS)); ap.add_argument('--clips-root', default='')
    ap.add_argument('--tag-dir', default=''); ap.add_argument('--partial', action='store_true', help='check mode: allow < 23 clips')
    a = ap.parse_args()
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment'
    assert hashlib.sha256(open(OO + '/code/readout4.py', 'rb').read()).hexdigest().startswith(PV.SHA), 'readout4.py changed'
    rows = a.rows.split(',')
    if a.clips_root:
        assert a.tag_dir and len(rows) == 1, 'check mode: one row, --tag-dir for the outputs'
        clips = {rows[0]: Path(a.clips_root)}
        outs = {r: a.tag_dir + '/%s_calls.json' % r.lower() for r in rows}; tab = a.tag_dir + '/rv2_probe_check.csv'
    else:
        bad = [r for r in rows if r not in ROWS]
        assert not bad, 'refused: not a probe row %s (RV2DEMO_* previews are never scored)' % bad
        clips = {r: Path(RUN) / ('clips_' + r) for r in rows}
        outs = {r: OO + '/T3r4/%s_calls.json' % r.lower().replace('rv2_', 'rv2_') for r in rows}; tab = OO + '/tables/rv2_probe.csv'
    for f in list(outs.values()) + [tab]:
        if os.path.exists(f):
            sys.exit('refusing to overwrite ' + f)
    import readout4 as R4
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    ref = {(c['recording'], c['point'], c['object']): c for c in json.load(open(OO + '/T3/pilot500_calls.json'))['calls']}
    cams, real, res, ncl = {}, {}, {}, {}
    for r in rows:
        res[r], ncl[r] = read_row(r, clips[r], rr, ref, cams, real, R4, g, sm, a.partial)
    lines = table(res)
    for l in lines:
        print(l)
    Path(outs[rows[0]]).parent.mkdir(parents=True, exist_ok=True); Path(tab).parent.mkdir(parents=True, exist_ok=True)
    for r in rows:
        with open(outs[r], 'x') as f:
            json.dump(dict(readout='v4 (frozen, as code/pilot_v4_score.py)', readout4_sha256=PV.SHA, thresholds=R4.THRESH,
                           clips=str(clips[r]), clips_per_point=ncl[r], numbers_fields=FIELDS,
                           truth='T2/scores/pins_p{k}.json FROZEN outcome (as T3/pilot500_calls.json)', calls=res[r]), f)
    with open(tab, 'x') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', ', '.join(list(outs.values()) + [tab]))


if __name__ == '__main__':
    main()
