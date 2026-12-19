"""cube_stacks video row (PROTOCOL.md rows 3, G-F1): the E3 read-out (readout_rule.read, unchanged) on each cube clip's
readout_frame.png against camera A's t_turn frame and masks; per cube p = share of seeds 0-1 read as moved. Compared with the
read-out on the REAL t_return frames of the same cubes (cube/readout_real.json). Session B, 2026-12-10.

    PYTHONPATH=.../released-from-rest/src python cube_video.py [--count]
--count: only counts finished clips (no statistic). Otherwise requires every usable DEV recording x seeds 0-1 at +0 and +8.
Writes oov2/cube/video_p{0,8}.json and oov2/tables/cube_video.csv.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from PIL import Image  # noqa: E402
from readout_rule import read  # noqa: E402
from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm  # noqa: E402
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
CU = OO + '/cube'
CL = OO + '/jobs/run_cube/clips'
SEEDS = (0, 1)
TAG = ''
if '--seeds4' in sys.argv:       # robustness row (PROTOCOL A3): seeds 0-3, separate outputs; seeds 0-1 files untouched
    SEEDS = (0, 1, 2, 3); TAG = '_s0-3'


def ci(x):
    x = np.asarray(x, float); bs = H.boot(x)
    return float(x.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def clip_dir(point, scene, seed):
    return '%s/p%d/%s/seed%d' % (CL, point, scene.replace('/', '__'), seed)


def main():
    count = '--count' in sys.argv
    if '--selftest' in sys.argv:        # the real t_return frame as the "clip": must reproduce cube/readout_real.json exactly
        RR = json.load(open(CU + '/readout_real.json')); bad = n = 0
        for s, fr in sorted(RR['frames'].items()):
            seq = g.Seq(s); A = sm.Cam(seq, fr['camera'], fr['t_turn'])
            F = sm.Cam(seq, fr['camera'], fr['t_return']).rgb
            out, _ = read(F, A, sorted(int(k) for k in RR['pins'][s]))
            for k, v in out.items():
                n += 1; bad += (not v['stayed']) != RR['pins'][s][str(k)]['moved']
            missing = set(RR['pins'][s]) - {str(k) for k in out}
            bad += len(missing)
        print('selftest: cubes', n, 'mismatches', bad, 'PASS' if bad == 0 else 'FAIL'); return
    RR = json.load(open(CU + '/readout_real.json'))
    real, frames = RR['pins'], RR['frames']
    rows = ['quantity,point,split,n_rec,n_cubes,video,real_readout,diff_video_minus_real,lo,hi,source']
    for point in (0, 8):
        P = json.load(open(CU + '/pins_p%d.json' % point))
        scenes = sorted({r['scene'] for r in P})
        fin = [s for s in scenes if all(os.path.exists(clip_dir(point, s, k) + '/FINISHED') for k in SEEDS)]
        print('point', point, 'recordings', len(scenes), 'with seeds 0-1 finished', len(fin), flush=True)
        if count:
            continue
        assert len(fin) == len(scenes), 'row incomplete: scored only when every recording x seeds 0-1 is finished'
        vid = {}
        for s in scenes:
            fr = frames[s]; seq = g.Seq(s)
            A = sm.Cam(seq, fr['camera'], fr['t_turn'])
            ids = sorted(int(k) for k in real[s])
            calls = {k: [] for k in ids}
            for sd in SEEDS:
                F = np.array(Image.open(clip_dir(point, s, sd) + '/readout_frame.png'))[..., :3]
                out, _ = read(F, A, ids)
                for k, v in out.items():
                    calls[k].append(not v['stayed'])
            vid[s] = {str(k): float(np.mean(v)) for k, v in calls.items() if len(v) == len(SEEDS)}
        json.dump(vid, open(CU + '/video%s_p%d.json' % (TAG, point), 'w'), indent=0)
        split = {(r['scene'], str(r['object'])): r for r in P}
        def per_rec(sel, f_video, f_real):
            a, b = [], []
            for s in scenes:
                ks = [k for k in vid[s] if k in real[s] and sel(split.get((s, k)))]
                if ks:
                    a.append(np.mean([f_video(vid[s][k]) for k in ks])); b.append(np.mean([f_real(real[s][k]) for k in ks]))
            return np.array(a), np.array(b)
        if point == 0:      # recall of really-moved cubes (p >= 0.5), video vs real read-out, same cubes
            a, b = per_rec(lambda r: r is not None and r['outcome'] > 0, lambda p: float(p >= 0.5), lambda v: float(v['moved']))
            d = ci(a - b)
            rows.append('recall_really_moved,0,all,%d,,%.4f,%.4f,%+.4f,%+.4f,%+.4f,cube/video' + TAG + '_p0.json' % (len(a), a.mean(), b.mean(), *d))
            a, b = per_rec(lambda r: r is not None, lambda p: p, lambda v: float(v['moved']))
            d = ci(a - b)
            rows.append('moved_call_rate,0,all,%d,,%.4f,%.4f,%+.4f,%+.4f,%+.4f,cube/video' + TAG + '_p0.json' % (len(a), a.mean(), b.mean(), *d))
        else:               # +8 survivors: video mean p vs real read-out moved-call rate, same cubes; movers recall
            a, b = per_rec(lambda r: r is not None and r['split'] == 'undecided', lambda p: p, lambda v: float(v['moved']))
            d = ci(a - b)
            rows.append('moved_call_rate,8,survivors,%d,,%.4f,%.4f,%+.4f,%+.4f,%+.4f,cube/video' + TAG + '_p8.json' % (len(a), a.mean(), b.mean(), *d))
            a, b = per_rec(lambda r: r is not None and r['split'] == 'visible' and r['outcome'] > 0, lambda p: float(p >= 0.5), lambda v: float(v['moved']))
            d = ci(a - b)
            rows.append('recall_really_moved,8,movers,%d,,%.4f,%.4f,%+.4f,%+.4f,%+.4f,cube/video' + TAG + '_p8.json' % (len(a), a.mean(), b.mean(), *d))
    if not count:
        open(OO + '/tables/cube_video%s.csv' % TAG, 'w').write('\n'.join(rows) + '\n')
        print('\n'.join(rows))


main()
