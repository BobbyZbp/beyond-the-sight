"""PR2 control (pin substitution without a ball): do the ground-truth pin poses alone move pins? For one recording, the filter
is re-run (as pr2_run), then for chosen members the forecast is rolled out with the ball parked 1 m behind its t_turn position
at rest, and the pins either as simulated + jitter (V0 switch) or set to the ground-truth pose (Vb switch, mode 'full') or the
ground-truth x, y and yaw-free placement (mode 'xy': only x, y replaced; z and orientation the member's own).
Reports per mode the largest pin displacement (m) and tilt (deg) at t_return against the truth's turn pose.
    python pr2_control.py --idx 0 [--n 50]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse, json, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pr2_run as P                  # noqa: E402
from pr2_run import FC, B, Fm, pb, H, E  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--idx', type=int, default=0); ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--point', type=int, default=0)
    a = ap.parse_args()
    its = E.items_for(a.point); s = P.dev()[a.idx]; it = its[s]
    g = dict(np.load(it['seen'], allow_pickle=True)); g['scene'] = ''
    (scene, obs), _ = FC.from_seen(g, pin_radius='belly90', ball_radius='const')
    cols = [b['column'] for b in scene['bodies']]
    times, t_ret = FC._times(g, None); sigma = FC._sigma(g, None, len(cols), cols)
    F = FC.TimedFilter()
    ens = F.assimilate_t(scene, obs, times, sigma, N=P.N, seed=P.SEED, proposal=None, vhat='two')
    gt = P.gt_state(s, g, scene)
    K = len(scene['bodies']); m = gt['ball_j']
    movable = [k for k, b in enumerate(scene['bodies']) if b['role'] != 'static']
    rolling = np.array([Fm.u_to_causes(u, K, ens['v_hat'])['rolling'] for u in ens['U']])
    members = sorted(set(np.argsort(rolling)[:a.n // 2].tolist() + list(range(a.n // 2))))
    truth = dict(np.load(it['sealed']))
    t_turn = float(times[-1])
    rng = np.random.default_rng(P.SEED + 1)
    draws = []
    for i in range(len(ens['U'])):
        dmu, de = rng.normal(0, 0.1 * P.SCALE_S, 2)
        sj = np.broadcast_to(np.asarray(sigma, float), (len(times), K)).mean(0)
        jit = rng.normal(0, 1, (K, 3)) * (P.SCALE_S * sj)[:, None]; jit[:, 2] = 0
        draws.append((dmu, de, jit))
    res = {}
    gpos_s = {j: (ps, qs) for j, (ps, qs) in gt['pins'].items()}
    gt_ball = obs['positions'][-1, m]
    print('ball: gt_state pos (scene) %s vs filter observation at t_turn %s: %.1f mm apart' % (
        np.round(gt['ball_pos'], 4), np.round(gt_ball, 4), 1000 * np.linalg.norm(gt['ball_pos'] - gt_ball)))
    for mode in ('V0', 'full', 'xy'):
        worst_d, worst_t, nmoved = 0.0, 0.0, 0
        for i in members:
            c = Fm.u_to_causes(ens['U'][i], K, ens['v_hat']); dmu, de, jit = draws[i]

            def apply(ids, c=c, dmu=dmu, de=de, jit=jit):
                mu = float(np.clip(c['mu'] + dmu, *B.PRIOR['mu'])); e = float(np.clip(c['e'] + de, *B.PRIOR['e']))
                pb.changeDynamics(0, -1, lateralFriction=mu, restitution=e, physicsClientId=F.w.cid)
                for k, uid in enumerate(ids):
                    pb.changeDynamics(uid, -1, lateralFriction=mu, restitution=e, physicsClientId=F.w.cid)
                    if k in movable:
                        p_, q_ = pb.getBasePositionAndOrientation(uid, physicsClientId=F.w.cid)
                        v_, w_ = pb.getBaseVelocity(uid, physicsClientId=F.w.cid)
                        pb.resetBasePositionAndOrientation(uid, (np.array(p_) + jit[k]).tolist(), q_, physicsClientId=F.w.cid)
                        pb.resetBaseVelocity(uid, v_, w_, physicsClientId=F.w.cid)
                p_, q_ = pb.getBasePositionAndOrientation(ids[m], physicsClientId=F.w.cid)
                pb.resetBasePositionAndOrientation(ids[m], [p_[0] - 1.0, p_[1], p_[2]], q_, physicsClientId=F.w.cid)
                pb.resetBaseVelocity(ids[m], [0, 0, 0], [0, 0, 0], physicsClientId=F.w.cid)
                for j, (ps, qs) in gpos_s.items():
                    if mode == 'full':
                        pb.resetBasePositionAndOrientation(ids[j], ps.tolist(), qs.tolist(), physicsClientId=F.w.cid)
                    elif mode == 'xy':
                        p_, q_ = pb.getBasePositionAndOrientation(ids[j], physicsClientId=F.w.cid)
                        pb.resetBasePositionAndOrientation(ids[j], [ps[0], ps[1], p_[2]], q_, physicsClientId=F.w.cid)
                    if mode != 'V0':
                        pb.resetBaseVelocity(ids[j], [0, 0, 0], [0, 0, 0], physicsClientId=F.w.cid)
            Ps, Qs = F._run(ens['scene0'], c, np.array([0.0, t_turn, t_ret]), switch=(t_turn, apply))
            pw, qw = FC.to_contract(scene, Ps[None], Qs[None])
            for j, b in enumerate(scene['bodies']):
                k = b['column']
                if b['role'] != 'object' or not truth['turn_valid'][k]:
                    continue
                y, d, tl = H.outcome(truth['turn_position'][k], truth['turn_quaternion'][k], pw[0, -1, j], qw[0, -1, j])
                worst_d = max(worst_d, float(d)); worst_t = max(worst_t, float(tl)); nmoved += int(y)
        res[mode] = dict(max_disp_m=worst_d, max_tilt_deg=worst_t, n_pin_member_moved=nmoved, members=len(members))
        print(mode, res[mode], flush=True)
    print(json.dumps(dict(scene=s, control=res)))


if __name__ == '__main__':
    main()
