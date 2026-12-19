"""GVID (METHOD_RULES M3) secondary, same-instrument comparisons (session B, 2026-12-10; asked by Bobby's prompt §4.2; written
after the M3 verdict, so descriptive only, it changes no verdict):
  (1) GVID and VIDEO-S01 (plain VACE seeds 0-1) against the read-out on the REAL frames, same pins, per-recording paired bootstrap;
  (2) the belief itself scored as a state: g_k (EGB cross-fitted p*, the gate) as a moved probability, Brier vs truth, against GVID's
      rendered-and-read p (what rendering through the video model loses or gains relative to the belief it was given);
  (3) recall of really-moved pins (p >= 0.5, i.e. at least one of the 2 seeds called moved; per-recording mean; NOT the F1 recall,
      which needs 2 of 4 seeds and pools over pins) and moved-call rate on pins that stayed, for GVID, VIDEO-S01, real read-out,
      belief; plus the threshold-free mean p on really-moved pins.
Also checks that the gates recomputed by e3_curve.gates equal the FIXED pins logged in every GVID clip.
Writes tables/gvid_extra.csv.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_curve as E  # noqa: E402
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'


def ci(x):
    x = np.asarray(x, float); bs = H.boot(x)
    return float(x.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    R = json.load(open(OO + '/T3/readout_real.json'))['pins']
    rows = ['point,split,quantity,row_a,row_b,n_rec,a,b,diff,lo,hi']
    bad = 0
    for p in (0, 8):
        G = E.gates(p, 2)
        for m in glob.glob(OO + '/jobs/run_video/clips_gvid/p%d/*/seed*/meta.json' % p):
            M = json.load(open(m)); sd = int(m.split('/')[-2][4:])
            if sorted(M['gate']['fixed']) != sorted(G[M['scene']]['fixed'][sd]):
                bad += 1
        truth = {(o['scene'], o['object']): o for o in json.load(open(OO + '/T2/scores/pins_p%d.json' % p))['pins'] if o['method'] == 'FROZEN'}
        gv = json.load(open(OO + '/T3/gvid_p%d.json' % p))['p']
        vs = json.load(open(OO + '/T3/video_s01_p%d.json' % p))['p']
        keys = sorted(set(gv) & set(vs))
        src = {}
        for k in keys:
            s, o = k.rsplit('|', 1)
            if o not in R.get(s, {}) or (s, int(o)) not in truth:
                continue
            g = G[s]['g']
            g = g.get(o, g.get(int(o))) if isinstance(g, dict) else None
            if g is None:
                continue
            src[k] = dict(s=s, t=truth[(s, int(o))], GVID=gv[k], VIDEO_S01=vs[k], REAL_READOUT=float(R[s][o]['moved']), BELIEF=float(g))
        splits = [('all', None)] + ([('survivors', 'undecided'), ('movers', 'visible')] if p == 8 else [])
        for split, sel in splits:
            ks = [k for k in src if sel is None or src[k]['t']['split'] == sel]
            scenes = sorted({src[k]['s'] for k in ks})
            def per_rec(f, filt=lambda k: True):
                out = {}
                for s in scenes:
                    v = [f(k) for k in ks if src[k]['s'] == s and filt(k)]
                    if v:
                        out[s] = float(np.mean(v))
                return out
            def comp(q, a, b, fa, fb, filt=lambda k: True):
                A = per_rec(fa, filt); B = per_rec(fb, filt); c = sorted(set(A) & set(B))
                d = ci([A[s] - B[s] for s in c])
                rows.append('%d,%s,%s,%s,%s,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f' % (p, split, q, a, b, len(c), np.mean([A[s] for s in c]),
                                                                              np.mean([B[s] for s in c]), *d))
            br = lambda r: (lambda k: (src[k][r] - src[k]['t']['outcome']) ** 2)
            for a, b in (('GVID', 'REAL_READOUT'), ('VIDEO_S01', 'REAL_READOUT'), ('GVID', 'BELIEF'), ('BELIEF', 'REAL_READOUT')):
                comp('brier_moved', a, b, br(a), br(b))
            mv = lambda k: src[k]['t']['outcome'] > 0
            st = lambda k: src[k]['t']['outcome'] == 0
            call = lambda r: (lambda k: float(src[k][r] >= 0.5))
            for a, b in (('GVID', 'REAL_READOUT'), ('VIDEO_S01', 'REAL_READOUT'), ('GVID', 'VIDEO_S01'), ('BELIEF', 'REAL_READOUT')):
                comp('recall_really_moved', a, b, call(a), call(b), mv)
                comp('call_rate_on_stayed', a, b, call(a), call(b), st)
            prob = lambda r: (lambda k: src[k][r])
            for a, b in (('GVID', 'REAL_READOUT'), ('VIDEO_S01', 'REAL_READOUT'), ('GVID', 'VIDEO_S01')):
                comp('meanp_on_really_moved', a, b, prob(a), prob(b), mv)
    rows.append('gate_check,,fixed_pins_mismatch_vs_clip_meta,,,%d,,,,,' % bad)
    open(OO + '/tables/gvid_extra.csv', 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))


main()
