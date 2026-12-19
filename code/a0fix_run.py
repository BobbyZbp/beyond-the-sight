"""A0FIX runner (task card A5 step 3): the corrected pin model (forecaster.py --fixed-pins --rolling-max 0.002, the T1 'A0FIX'
args) on any list of TRAIN development recordings at look point +0, +2 or +8, into a NEW output folder; plus exact replay
of chosen members with per-frame trajectories (as sys_replay3.py / sys_replay.py do for A0).
The backend's pin-profile path is redirected by a0fix_backend.py (imported first; backend.py unchanged).
CPU only; one thread per process; --procs worker processes (forecaster's own pool), default 1.

    python a0fix_run.py run --point 0|2|8 --out NEW_DIR [--scenes a,b | --idx 0,60,120] [--procs 1]
        -> NEW_DIR/seen/ (index.json + links to the official seen files), NEW_DIR/forecasts/A0FIX/<item>.npz + _forecaster_log.json
    python a0fix_run.py replay --point 0|2 --scene bowling/train/scene_00001 --members 0,5,9 --out FILE.npz
    from a0fix_run import run, replay
Golden check (A5): a0fix_golden.py; result oov2/a0fix_restore/golden/golden_check.json.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse, json, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a0fix_backend as AB           # noqa: E402  (redirects the pin profile before anything builds a pin)
import forecaster as FC              # noqa: E402
import egb as E                      # noqa: E402

OO = E.OO
ARGS = ['--method', 'A0', '--N', '1000', '--scale-s', '4.0', '--seed', '0', '--pin-radius', 'belly90', '--ball-radius', 'const',
        '--vhat', 'two', '--fixed-pins', '--rolling-max', '0.002']        # = T1 'A0FIX' (t1_units.py VARIANTS), asserted in a0fix_golden
STORED = ('/pscratch/sd/b/bobby/rfr_b/oov2/T1', '/pscratch/sd/b/bobby/rfr_b/deps', '/pscratch/sd/b/bobby/rfr_b/oov2/sys',
          '/pscratch/sd/b/bobby/rfr_b/oov2/T2', '/pscratch/sd/b/bobby/rfr_b/oov2/T3', '/pscratch/sd/b/bobby/rfr_b/oov2/TEST')


def dev():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def run(scenes, point, out, procs=1):
    """A0FIX filter + forecast (N 1000, filter default_rng(0), forecast default_rng(1)) for `scenes` at `point` into `out`
    (must be new / not a stored result folder). Returns the forecaster log dict."""
    out = os.path.abspath(out)
    assert not any(out == s or out.startswith(s + '/') for s in STORED), 'never write into stored result folders: ' + out
    assert not os.path.exists(out + '/forecasts/A0FIX/_forecaster_log.json'), 'output exists: ' + out
    its = E.items_for(point)                                         # asserts TRAIN ('/train/') recordings only
    seen = out + '/seen'; os.makedirs(seen, exist_ok=True)
    items = []
    for s in scenes:
        assert '/train/' in s and s in its, s
        it = its[s]; f = os.path.basename(it['seen'])
        idx = {x['item']: x for x in json.load(open(os.path.dirname(it['seen']) + '/index.json'))['items']}[it['item']]
        if not os.path.exists(seen + '/' + f):
            os.symlink(it['seen'], seen + '/' + f)
        items.append(idx)
    json.dump({'items': items}, open(seen + '/index.json', 'w'), indent=1)
    t0 = time.time()
    FC.main(ARGS + ['--procs', str(procs), '--seen', seen, '--out', out + '/forecasts/A0FIX'])
    log = json.load(open(out + '/forecasts/A0FIX/_forecaster_log.json'))
    bad = [r['item'] for r in log['items'] if r['status'] != 'ok']
    print('A0FIX run: %d items, %d not ok %s, %.0f s wall, %d procs' % (len(items), len(bad), bad, time.time() - t0, procs), flush=True)
    return log


def replay(scene, point, members):
    """per-frame trajectories (t_turn .. t_return, every real frame) of the chosen A0FIX members: the filter is re-run exactly,
    only these members are rolled out (sys_replay.replay_item with the A0FIX settings). Returns dict(Pout (M, F, K, 3),
    Qout (M, F, K, 4), frames, ft, dpos/dang = end-state check vs the stored A0FIX member, wdiff, seconds)."""
    import sys_replay as R                                          # imports the same (redirected) backend module
    R.set_teacher('A0FIX', point)
    it = E.items_for(point)[scene]
    R.run_args(it, 'A0FIX', point)                                  # the stored run's args, asserted
    return R.replay_item(it, 'A0FIX', point, np.asarray(members, int), None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['run', 'replay'])
    ap.add_argument('--point', type=int, required=True, choices=[0, 2, 8]); ap.add_argument('--out', required=True)
    ap.add_argument('--scenes', default=''); ap.add_argument('--idx', default=''); ap.add_argument('--procs', type=int, default=1)
    ap.add_argument('--scene', default=''); ap.add_argument('--members', default='')
    a = ap.parse_args()
    if a.cmd == 'run':
        d = dev()
        sc = a.scenes.split(',') if a.scenes else [d[int(i)] for i in a.idx.split(',')] if a.idx else d
        run(sc, a.point, a.out, a.procs)
    else:
        assert not os.path.exists(a.out) and not any(os.path.abspath(a.out).startswith(s + '/') for s in STORED)
        r = replay(a.scene, a.point, [int(x) for x in a.members.split(',')])
        np.savez_compressed(a.out, position=r['Pout'], quaternion=r['Qout'], frames=r['frames'], frame_times_s=r['ft'],
                            members=np.array([int(x) for x in a.members.split(',')]), check_max_end_pos_diff_m=r['dpos'],
                            check_max_end_angle_diff_deg=r['dang'], check_max_assim_weight_diff=r['wdiff'], teacher='A0FIX')
        print('replay %s +%d: end-state diff %.2e m, %.2e deg, weights %.1e, %.0f s' % (a.scene, a.point, r['dpos'], r['dang'], r['wdiff'], r['seconds']))


if __name__ == '__main__':
    main()
