"""Exact replay of sampled ensemble members with full trajectories (task card A3 part 1). CPU, one process per call.
How: the forecaster (released-from-rest/.../gs_physics/forecaster.py, the program that wrote A0 and A0FIX) is deterministic
given the seen file and seed 0: assimilate_t uses default_rng(seed); forecast_t uses default_rng(seed + 1) with a fixed
number of draws per member in member order; every rollout starts with resetSimulation. U (the particle states) was NOT
stored (no --export-dir), so the filter is re-run exactly (same code, same args as the run's _forecaster_log.json), then only
the chosen members are rolled out, consuming the model-error draws of the skipped members so the stream stays aligned.
The rollout keeps the pose of every simulated body at every real frame (the same frame_times the original run used:
glimpse start .. t_return). Objects not simulated keep their last seen pose (as the forecaster). Check: replayed end state
vs the stored member end state, max position difference (m) and max rotation angle (deg) over objects; FAILED (no file
written) unless < 1 mm and < 1 deg. Assimilation weights are compared to the stored weights as a first check.
    python sys_replay.py --row SYS|NAIVE --point 0|2 --set test3|demo|all [--scenes a,b]
Output: <K4 dir>/<item>_K4_traj.npz (position (4, frames, objects, 3), quaternion (4, frames, objects, 4), frames,
frame_times_s, member_index, check values) + <K4 dir>/_replay_log_<set>.json.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse, json, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
GS = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/setup/gs_physics'
sys.path.insert(0, GS)
import forecaster as FC              # noqa: E402
import backend as B                  # noqa: E402
import filter as Fm                  # noqa: E402
import pybullet as pb                # noqa: E402

OO = E.OO
ROW = {'SYS': dict(dir=OO + '/sys/belief2/SYS/p%d', teacher='A0FIX'),
       'NAIVE': dict(dir=OO + '/sys/naive/p%d', teacher='A0')}


def set_teacher(teacher, point):
    """the run's own args (checked against its _forecaster_log.json)"""
    if teacher == 'A0FIX':
        B.PRIOR['rolling'] = (0.0, 0.002)
        B.PIN_PROPS_ON_CAPSULE = True; B.PIN_COM = 0.0568; B.PIN_INERTIA = 'profile'


def run_args(it, teacher, point):
    if teacher == 'A0FIX':
        f = OO + '/T1/runs_u/basefix_p%d/%s/forecasts/A0FIX/_forecaster_log.json' % (point, it['item'].rsplit('__L', 1)[0])
    else:
        f = os.path.dirname(it['A0']) + '/_forecaster_log.json'
    a = json.load(open(f))['args']
    want = dict(method='A0', N=1000, scale_s=4.0, seed=0, pin_radius='belly90', ball_radius='const', vhat='two', fps=None, sigma=None,
                sigma_mover=None, proposal=None, objects=None)
    for k, v in want.items():
        assert a.get(k) == v, (f, k, a.get(k), v)
    assert bool(a.get('fixed_pins')) == (teacher == 'A0FIX') and (a.get('rolling_max') == (0.002 if teacher == 'A0FIX' else None))
    assert a.get('split_fixed') is None and a.get('mass_shared') is None
    return a


def forecast_members(F, ens, times_seen, t_ret, sigma_jit, scale_s, seed, frame_times, members):
    """forecaster.TimedFilter.forecast_t with rollouts only for `members` (draws of the others consumed in order)"""
    rng = np.random.default_rng(seed + 1)
    scene0 = ens['scene0']; K = len(scene0['bodies'])
    movable = [k for k, b in enumerate(scene0['bodies']) if b['role'] != 'static']
    t_turn = float(times_seen[-1])
    ft = np.asarray(frame_times, float)
    out = {}
    P_ = B.PRIOR
    want = set(int(m) for m in members)
    for i, u in enumerate(ens['U']):
        c = Fm.u_to_causes(u, K, ens['v_hat'])
        dmu, de = rng.normal(0, 0.1 * scale_s, 2)
        sj = np.broadcast_to(np.asarray(sigma_jit, float), (len(times_seen), K)).mean(0)
        jit = rng.normal(0, 1, (K, 3)) * (scale_s * sj)[:, None]; jit[:, 2] = 0
        if i not in want:
            continue

        def apply(ids, c=c, dmu=dmu, de=de, jit=jit):
            mu = float(np.clip(c['mu'] + dmu, *P_['mu'])); e = float(np.clip(c['e'] + de, *P_['e']))
            if B.SPLIT_FIXED is None:
                pb.changeDynamics(0, -1, lateralFriction=mu, restitution=e, physicsClientId=F.w.cid)
            for k, uid in enumerate(ids):
                if B.SPLIT_FIXED is None:
                    pb.changeDynamics(uid, -1, lateralFriction=mu, restitution=e, physicsClientId=F.w.cid)
                if k in movable:
                    p_, q_ = pb.getBasePositionAndOrientation(uid, physicsClientId=F.w.cid)
                    v_, w_ = pb.getBaseVelocity(uid, physicsClientId=F.w.cid)
                    pb.resetBasePositionAndOrientation(uid, (np.array(p_) + jit[k]).tolist(), q_, physicsClientId=F.w.cid)
                    pb.resetBaseVelocity(uid, v_, w_, physicsClientId=F.w.cid)
        P, Q = F._run(scene0, c, ft, switch=(t_turn, apply))
        out[i] = (P, Q)
    return out


def qangle(q1, q2):
    d = np.abs(np.sum(np.asarray(q1) * np.asarray(q2), -1)) / (np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1))
    return np.degrees(2 * np.arccos(np.clip(d, 0, 1)))


def replay_item(it, teacher, point, members, a):
    t0 = time.time()
    g = dict(np.load(it['seen'], allow_pickle=True)); g['scene'] = ''
    res, why = FC.from_seen(g, pin_radius='belly90', ball_radius='const')
    assert res is not None, why
    scene, obs = res
    cols = [b['column'] for b in scene['bodies']]
    times, t_ret = FC._times(g, None)
    sigma = FC._sigma(g, None, len(cols), cols)
    F = FC.TimedFilter()
    ens = F.assimilate_t(scene, obs, times, sigma, N=1000, seed=0, proposal=None, vhat='two')
    stored = np.load(it[teacher])
    wdiff = float(np.abs(ens['w'] - stored['weight']).max())
    t_assim = time.time() - t0
    frames = np.asarray(g['frames']); ret_frame = int(g['t_return_frame'])
    after = np.arange(frames[-1] + 1, ret_frame + 1)
    t_after = times[-1] + (after - frames[-1]) * ((t_ret - times[-1]) / max(ret_frame - frames[-1], 1))
    ft = np.concatenate([times, t_after]); fr_all = np.concatenate([frames, after])
    R = forecast_members(F, ens, times, t_ret, sigma, 4.0, 0, ft, members)
    Korig = len(np.asarray(g['object_ids']))
    P_in, Q_in, V_in = np.asarray(g['position'], float), np.asarray(g['quaternion'], float), np.asarray(g['valid'], bool)
    keep = np.where(fr_all >= frames[-1])[0]                       # t_turn (last look frame) .. t_return
    Pout = np.full((len(members), len(keep), Korig, 3), np.nan); Qout = np.full((len(members), len(keep), Korig, 4), np.nan)
    for c in range(Korig):
        if c not in cols and V_in[:, c].any():
            i = int(np.nonzero(V_in[:, c])[0][-1]); Pout[:, :, c] = P_in[i, c]; Qout[:, :, c] = Q_in[i, c]
    for n, m in enumerate(members):
        pw, qw = FC.to_contract(scene, R[int(m)][0][None], R[int(m)][1][None])
        for j, c in enumerate(cols):
            Pout[n, :, c] = pw[0, keep, j]; Qout[n, :, c] = qw[0, keep, j]
    SP, SQ = stored['position'][members], stored['quaternion'][members]
    ok = np.isfinite(SP).all(-1)
    dpos = float(np.nanmax(np.where(ok, np.linalg.norm(Pout[:, -1] - SP, axis=-1), 0)))
    dang = float(np.nanmax(np.where(ok, qangle(Qout[:, -1], SQ), 0)))
    return dict(Pout=Pout, Qout=Qout, frames=fr_all[keep], ft=ft[keep], dpos=dpos, dang=dang, wdiff=wdiff,
                t_assim=t_assim, seconds=time.time() - t0, n_frames=len(keep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', required=True, choices=list(ROW)); ap.add_argument('--point', type=int, required=True, choices=[0, 2, 8])
    ap.add_argument('--set', required=True, choices=['test3', 'demo', 'all']); ap.add_argument('--scenes', default='')
    a = ap.parse_args()
    R = ROW[a.row]; teacher = R['teacher']; D = R['dir'] % a.point
    set_teacher(teacher, a.point)
    its = E.items_for(a.point)
    dev = sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])
    assert set(dev) == set(its), 'dev list'
    if a.scenes:
        scenes = a.scenes.split(',')
    elif a.set == 'test3':
        scenes = dev[:3]
    elif a.set == 'demo':
        scenes = [dev[i] for i in range(0, 120, 10)]
    else:
        scenes = dev
    logf = D + '/_replay_log_%s.json' % a.set
    log = json.load(open(logf)) if os.path.exists(logf) else {}
    for s in scenes:
        it = its[s]
        out = D + '/%s_K4_traj.npz' % it['item']
        if os.path.exists(out):
            continue
        run_args(it, teacher, a.point)
        z = np.load(D + '/%s_K4.npz' % it['item'])
        members = np.asarray(z['member_index'], int)
        r = replay_item(it, teacher, a.point, members, a)
        assert np.allclose(z['position'], np.load(it[teacher])['position'][members], equal_nan=True)
        good = r['dpos'] < 1e-3 and r['dang'] < 1.0
        if good:
            np.savez_compressed(out, position=r['Pout'], quaternion=r['Qout'], frames=r['frames'], frame_times_s=r['ft'],
                                member_index=members, teacher=teacher, check_max_end_pos_diff_m=r['dpos'],
                                check_max_end_angle_diff_deg=r['dang'], check_max_assim_weight_diff=r['wdiff'],
                                note='exact replay: forecaster re-run (seed 0), only these members rolled out; frames t_turn..t_return')
        log[it['item']] = dict(scene=s, status='OK' if good else 'FAILED', max_end_pos_diff_m=r['dpos'], max_end_angle_diff_deg=r['dang'],
                               max_assim_weight_diff=r['wdiff'], seconds=round(r['seconds'], 1), assim_seconds=round(r['t_assim'], 1),
                               n_frames=r['n_frames'], members=members.tolist())
        json.dump(log, open(logf, 'w'), indent=0)
        print(a.row, a.point, s, log[it['item']]['status'], 'dpos %.2e m dang %.2e deg wdiff %.1e, %.0fs (assim %.0fs), frames %d' % (
            r['dpos'], r['dang'], r['wdiff'], r['seconds'], r['t_assim'], r['n_frames']), flush=True)


if __name__ == '__main__':
    main()
