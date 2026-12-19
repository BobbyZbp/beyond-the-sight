"""Same-instrument view of the video row (descriptive; the F1 verdict is decide_f1 in score.py, rule A-F1 in decision.md).
For each scored point and split (all, survivors, movers): on the pins the read-out could read, the video's mean p (share of its
seeds read as moved) against the read-out's call on the REAL return frame of the same pin, and the real rate.
Paired by recording: per recording mean over its pins of (video p - real-frame call); bootstrap over recordings (harness.boot,
10,000, default_rng(0)). Also recall on really-moved pins (p >= 0.5 vs real-frame call), and the per-recording mean moved Brier of the video and of the
real-frame calls (the latter = what a video identical to the real footage would score through this read-out).
  python video_vs_readout.py -> tables/video_vs_readout.csv
"""
import json, os, sys
import numpy as np
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
R = json.load(open(OO + '/T3/readout_real.json'))['pins']
out = ['point,split,n_pins,n_rec,real_rate,video_mean_p,realframe_call_rate,diff_video_minus_realframe,ci_lo,ci_hi,'
       'video_recall_moved,realframe_recall_moved,n_really_moved,video_brier_moved,realframe_brier_moved,source']
for p in (0, 2, 8):
    fv = OO + '/T3/video_p%d.json' % p
    if not os.path.exists(fv):
        continue
    V = json.load(open(fv))['p']
    pins = {(o['scene'], o['object']): o for o in json.load(open(OO + '/T2/scores/pins_p%d.json' % p))['pins'] if o['method'] == 'FROZEN'}
    for split, sel in (('all', None), ('survivors', 'undecided'), ('movers', 'visible')):
        rows = []
        for key, pv in V.items():
            s, k = key.rsplit('|', 1)
            o = pins[(s, int(k))]
            if sel and o['split'] != sel:
                continue
            rr = R.get(s, {}).get(k)
            if rr is None:
                continue
            rows.append((s, pv, float(rr['moved']), o['outcome']))
        if not rows:
            continue
        S = sorted({r[0] for r in rows})
        d = np.array([np.mean([r[1] - r[2] for r in rows if r[0] == s]) for s in S])
        bs = H.boot(d)
        mv = [r for r in rows if r[3] == 1]
        out.append('%d,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s,%s,%d,%.4f,%.4f,oov2/T3/video_p%d.json + oov2/T3/readout_real.json' % (
            p, split, len(rows), len(S), np.mean([r[3] for r in rows]), np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows]),
            d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5),
            '%.4f' % np.mean([r[1] >= 0.5 for r in mv]) if mv else '', '%.4f' % np.mean([r[2] for r in mv]) if mv else '', len(mv),
            np.mean([np.mean([(r[1] - r[3]) ** 2 for r in rows if r[0] == s]) for s in S]),
            np.mean([np.mean([(r[2] - r[3]) ** 2 for r in rows if r[0] == s]) for s in S]), p))
open(OO + '/tables/video_vs_readout.csv', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
