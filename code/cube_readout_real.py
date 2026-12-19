"""cube_stacks instrument gate (PROTOCOL.md rows 2): the E3 read-out rule (readout_rule.read, unchanged) on the REAL camera-A
t_return frame of the usable DEV recordings, reference = camera A's t_turn frame and masks; camera A = sorted(camera ids)[0].
Truth per cube = harness outcome (oov2/cube/pins_p{0,8}.json from code/cube_rows.py). Session B, 2026-12-10.

    PYTHONPATH=.../released-from-rest/src python cube_readout_real.py
Writes oov2/cube/readout_real.json and oov2/tables/cube_readout_real.csv.
"""
import json
import sys

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from readout_rule import read  # noqa: E402
from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm  # noqa: E402
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
CU = OO + '/cube'


def ci(per):
    per = np.asarray(per, float)
    bs = H.boot(per)
    return float(per.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    tt = {r['scene']: r for r in json.load(open(CU + '/tturn_dev.json'))['rows']}
    p0 = json.load(open(CU + '/pins_p0.json')); p8 = json.load(open(CU + '/pins_p8.json'))
    truth0 = {}
    for r in p0:
        truth0.setdefault(r['scene'], {})[int(r['object'])] = r['outcome']
    res, frames = {}, {}
    for s in sorted(truth0):
        seq = g.Seq(s)
        t = int(tt[s]['t_turn_index']); tf, tr = int(seq.meta['frames'][t]), int(seq.meta['frames'][-1])
        a = sorted(seq.cam_ids)[0]
        A, R = sm.Cam(seq, a, tf), sm.Cam(seq, a, tr)
        out, _ = read(R.rgb, A, sorted(truth0[s]))
        res[s] = {str(k): dict(moved=not v['stayed'], frac=v['frac'], truth=truth0[s][k]) for k, v in out.items()}
        frames[s] = dict(camera=a, t_turn=tf, t_return=tr)
        print(s[-5:], a, tf, tr, 'readable', len(out), 'of', len(truth0[s]), flush=True)
    json.dump(dict(frames=frames, pins=res), open(CU + '/readout_real.json', 'w'), indent=0)
    rows = ['quantity,point,split,n_rec,n_cubes,mean,lo,hi,source']
    # +0: recall on really-moved cubes and moved-call rate (all cubes are survivors at +0)
    rec = [s for s in res if any(v['truth'] for v in res[s].values())]
    per_recall = [np.mean([v['moved'] for v in res[s].values() if v['truth']]) for s in rec]
    m, lo, hi = ci(per_recall)
    rows.append('recall_really_moved,0,all,%d,%d,%.4f,%.4f,%.4f,cube/readout_real.json' % (len(rec), sum(sum(v['truth'] > 0 for v in res[s].values()) for s in rec), m, lo, hi))
    per_call = [np.mean([v['moved'] for v in res[s].values()]) for s in res if res[s]]
    m, lo, hi = ci(per_call)
    rows.append('moved_call_rate,0,all,%d,%d,%.4f,%.4f,%.4f,cube/readout_real.json' % (len(per_call), sum(len(res[s]) for s in res), m, lo, hi))
    per_fp = [np.mean([v['moved'] for v in res[s].values() if not v['truth']]) for s in res if any(not v['truth'] for v in res[s].values())]
    m, lo, hi = ci(per_fp)
    rows.append('false_alarm_rate_stayed,0,all,%d,,%.4f,%.4f,%.4f,cube/readout_real.json' % (len(per_fp), m, lo, hi))
    # +8 survivors: moved-call rate on the real frames of the same survivor cubes
    surv = {}
    for r in p8:
        if r['split'] == 'undecided' and r['scene'] in res and str(r['object']) in res[r['scene']]:
            surv.setdefault(r['scene'], []).append(res[r['scene']][str(r['object'])]['moved'])
    per8 = [np.mean(v) for v in surv.values()]
    if per8:
        m, lo, hi = ci(per8)
        rows.append('moved_call_rate,8,survivors,%d,%d,%.4f,%.4f,%.4f,cube/readout_real.json' % (len(per8), sum(len(v) for v in surv.values()), m, lo, hi))
    n = sum(len(d) for d in res.values()); nall = sum(len(d) for d in truth0.values())
    rows.append('readable_share,0,all,%d,%d,%.4f,,,cube/readout_real.json' % (len(res), nall, n / max(nall, 1)))
    open(OO + '/tables/cube_readout_real.csv', 'w').write('\n'.join(rows) + '\n')
    print('\n'.join(rows))


main()
