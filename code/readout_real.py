"""Real-frame read-out (first half of G0c): the E3 read-out rule (results/render_test/e3_readout/readout_rule.py, unchanged)
applied to the REAL camera-A frame at t_return of the 126 curve recordings, reference = camera A's t_turn frame and masks
(t_turn, t_return of the candidate roles, tturn_candidate.json). Truth = the curve's outcome per scored pin (harness rule).

    PYTHONPATH=/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src python readout_real.py [--quick]
Writes oov2/T3/readout_real.json (per pin: read moved, frac, truth) and tables/g0c_real.csv.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
from readout_rule import read  # noqa: E402
from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE'
CC8 = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/CURVE_CORRECTED/curve_corrected_p8.json'


def main():
    quick = '--quick' in sys.argv
    trow = {r['scene']: r for r in json.load(open(RC + '/tturn_candidate.json'))['rows']}
    truth = {}
    for o in json.load(open(CC8))['pins']:
        if o['method'] == 'FROZEN':
            truth.setdefault(o['scene'], {})[int(o['object'])] = o['outcome']
    scenes = sorted(truth)
    assert len(scenes) == 126 and all('/train/' in s for s in scenes)
    if quick:
        scenes = scenes[:3]
    res, frames = {}, {}
    for s in scenes:
        seq = g.Seq(s)
        tt, tr = int(trow[s]['t_turn_frame']), int(trow[s]['t_return_frame'])
        a = sorted(seq.cam_ids)[0]
        A, R = sm.Cam(seq, a, tt), sm.Cam(seq, a, tr)
        out, ball = read(R.rgb, A, sorted(truth[s]))
        res[s] = {str(k): dict(moved=not v['stayed'], frac=v['frac'], truth=truth[s][k]) for k, v in out.items()}
        frames[s] = dict(camera=a, t_turn=tt, t_return=tr)
        print(s[-5:], a, tt, tr, 'readable', len(out), 'of', len(truth[s]), flush=True)
    pins = [v for d in res.values() for v in d.values()]
    n = len(pins); acc = sum((p['moved'] == bool(p['truth'])) for p in pins) / n
    tp = sum(p['moved'] and p['truth'] for p in pins); fn = sum((not p['moved']) and p['truth'] for p in pins)
    fp = sum(p['moved'] and not p['truth'] for p in pins); tn = n - tp - fn - fp
    summ = dict(recordings=len(scenes), scored_pins=sum(len(truth[s]) for s in scenes), readable_pins=n, accuracy=acc, tp=tp, fn=fn, fp=fp, tn=tn,
                recall_moved=tp / max(tp + fn, 1), pass_080=acc >= 0.80)
    print(json.dumps(summ))
    if not quick:
        json.dump(dict(summary=summ, frames=frames, pins=res), open(OO + '/T3/readout_real.json', 'w'), indent=0)
        with open(OO + '/tables/g0c_real.csv', 'w') as f:
            f.write('quantity,value,source\n')
            for k, v in summ.items():
                f.write('%s,%s,oov2/T3/readout_real.json (code/readout_real.py)\n' % (k, v))


main()
