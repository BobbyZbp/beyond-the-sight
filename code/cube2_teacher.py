"""CUBE PORT 2 teacher: the A0 particle filter on cube_stacks DEV (cube2_model box world, driven mover with the cross-fitted donor
prior). Outcome-blind: reads the look (cube2_lib.look) + the frame number of t_return + the prior file; writes forecasts only.

    python cube2_teacher.py run --point 2 [--N 1000] [--procs 1] [--scenes a,b | --limit n] [--out DIR]
        -> DIR/<item>.npz (position (N, K, 3), quaternion (N, K, 4), weight (N,): the harness forecast format, final pose at
           t_return per particle, world frame, every object column) + DIR/_log.jsonl (one line per recording)
    resumable: a recording whose npz loads is skipped; per-recording done = the npz (atomic rename).
Item name: <scene with __>__L<1 + point> (port 1's rule). N 1000, seed 0, scale s 4, vhat 'two' (A0).
"""
import argparse
import json
import os
import resource
import sys
import time
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np  # noqa: E402

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cube2_lib as C  # noqa: E402
import cube2_model as M  # noqa: E402
import cube2_prior as PR  # noqa: E402


def item_name(scene, point):
    return scene.replace('/', '__') + '__L%d' % (1 + point)


_PRIOR = {}


def prior(point):
    if point not in _PRIOR:
        _PRIOR[point] = json.load(open(C.P2 + '/mover_prior_p%d.json' % point))
    return _PRIOR[point]


def run_item(args):
    scene, point, N, outdir = args
    name = item_name(scene, point)
    out = os.path.join(outdir, name + '.npz')
    if os.path.exists(out):
        try:
            with np.load(out) as z:
                if z['position'].shape[0] > 0:
                    return dict(item=name, scene=scene, status='exists')
        except Exception:
            pass
    t0 = time.time()
    try:
        g = C.look(scene, point)
        res, why = M.build(g, one_frame_ok=(point == 0))
        if res is None:
            return dict(item=name, scene=scene, status='not run: ' + why, seconds=round(time.time() - t0, 1))
        scene_, obs, info = res
        times, t_ret = FCtimes(g)
        sig = M.sigma_of(scene_, len(times))
        don = PR.donors_for(prior(point), scene, C.folds()[scene])
        F = M.CubeFilter2(donors=don, t_look_end=float(times[-1]))
        if point == 0:   # +0 prior (C64 (1)): direction mover -> nearest cube (scene x axis), A0 turn +-10 deg on it; the mover then
            F.vhat_override = np.array([1.0, 0.0])   # follows the donor's path from ITS t_turn (its first step = the donor's turn velocity)
        ens = F.assimilate_t(scene_, obs, times, sig, N=N, seed=M.SEED, proposal=None, vhat='two')
        t1 = time.time()
        Ps, Qs, _ = F.forecast_c(ens, times, t_ret, sig, seed=M.SEED, frame_times=np.array([t_ret]))
        posK, quatK = M.to_K(g, scene_, Ps, Qs)
        mv = [j for j, b in enumerate(scene_['bodies']) if b['role'] == 'mover'][0]
        K = len(scene_['bodies'])
        donor_idx = np.array([F.donor_index(M.FM.u_to_causes(u, K, ens['v_hat']), mv) for u in ens['U']])
        rep = ens['report']; w = ens['w']
        try:
            M.pb.disconnect(F.w.cid)          # one PyBullet client per recording (without this the process grows ~35 MB per recording)
        except Exception:
            pass
        M.write_npz(out, position=posK, quaternion=quatK, weight=w, U=ens['U'], loglik=ens['loglik'], v_hat=ens['v_hat'],
                    donor_index=donor_idx, donor_scenes=np.array([d['scene'] for d in don]), notes=np.array(scene_['notes'] or ['']))
        return dict(item=name, scene=scene, status='ok', seconds=round(time.time() - t0, 1), seconds_forecast=round(time.time() - t1, 1),
                    N=N, n_donors=len(don), assim={k: rep[k] for k in ('ess_initial', 'n_stages', 'unique_final', 'rollouts')},
                    ess_final=float(1.0 / np.sum((w / w.sum()) ** 2)), residual_pairs=info['residual_pairs'],
                    peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    except Exception as e:
        return dict(item=name, scene=scene, status='error: %r' % e, tb=traceback.format_exc()[-800:], seconds=round(time.time() - t0, 1))


def FCtimes(g):
    return M.FC._times(g, None)


def cmd_run(a):
    point = a.point
    outdir = a.out or '%s/teacher/p%d' % (C.P2, point)
    os.makedirs(outdir, exist_ok=True)
    scenes = a.scenes.split(',') if a.scenes else C.recordings(point)
    if a.limit:
        scenes = scenes[:a.limit]
    assert set(scenes) <= set(C.recordings(point))
    print('point', point, 'items', len(scenes), 'N', a.N, 'procs', a.procs, time.strftime('%F %T'), flush=True)
    log = open(outdir + '/_log.jsonl', 'a')
    jobs = [(s, point, a.N, outdir) for s in scenes]
    if a.procs > 1:
        from multiprocessing import get_context
        with get_context('fork').Pool(a.procs, maxtasksperchild=4) as pool:
            it = pool.imap_unordered(run_item, jobs, chunksize=1)
            for r in it:
                r['point'] = point; r['time'] = time.strftime('%F %T')
                log.write(json.dumps(r, default=float) + '\n'); log.flush()
                print(r['item'], r['status'], r.get('seconds'), flush=True)
    else:
        for j in jobs:
            r = run_item(j)
            r['point'] = point; r['time'] = time.strftime('%F %T')
            log.write(json.dumps(r, default=float) + '\n'); log.flush()
            print(r['item'], r['status'], r.get('seconds'), r.get('assim', ''), flush=True)
    log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--point', type=int, default=2); ap.add_argument('--N', type=int, default=M.N_PART)
    ap.add_argument('--procs', type=int, default=1); ap.add_argument('--scenes', default=''); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    cmd_run(a)


if __name__ == '__main__':
    main()
