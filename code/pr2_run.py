"""PR2 probe (cards/PR2_probe_physics_bottleneck.md; decision.md C22): which input error makes the physics teacher A0 miss at
the shortest look? PROBE, exploratory; changes nothing of the system. CPU only, one thread per process.

A0 = forecaster.py --method A0 --N 1000 --scale-s 4.0 --seed 0 --pin-radius belly90 --ball-radius const --vhat two (the
stored run's args are asserted, sys_replay.run_args), UNPATCHED backend (no a0fix_backend import). Per recording the filter
(assimilate_t, default_rng(0)) is re-run once, then the forecast loop of TimedFilter.forecast_t (default_rng(1), the same
draws per member in member order) is run once per variant; only the function applied at t_turn (the switch) differs:
  V0  = A0 unchanged (friction / restitution offsets, pose jitter N(0, (4 sigma)^2) in x, y on every movable body).
  Va  = V0, then the BALL at t_turn is overwritten in every member (ORACLE: uses frames after the turn):
        x, y = ground-truth ball centre at t_turn (z, orientation: the member's own); linear velocity x, y = ground-truth
        velocity (least squares line over the ground-truth ball centres of frames t_turn-2 .. t_turn+2 that are before the
        recording's first contact frame, so t_turn+1, t_turn+2 enter when they precede contact); vz the member's own;
        angular velocity = rolling without slipping for that velocity (w = (-vy/r, vx/r, 0), the backend's start rule).
        The ball gets no jitter. Pins as V0 (their simulated pose + jitter).
  Vb  = V0, then every simulated PIN valid in the ground truth at t_turn is overwritten: x, y = ground-truth position at t_turn
        (latest valid annotated pose <= t_turn, as the scorer's truth), transformed exactly as the filter's observations
        (forecaster.from_seen); z and orientation the member's own (upright model pin); linear and angular velocity 0; no
        jitter. Ball as V0. (pr2_control.py: writing the full annotated pose, z and tilt included, topples pins with the
        ball parked away: 181 pin-member moves in 50 members of dev 0; x, y only: 0.)
  Vc  = Va and Vb together.
  Vd  = Vc substitutions with ONE deterministic member: causes = weighted mean of the members' u (filter output), no model
        error (no friction / restitution offset, no jitter); weight 1.
  Members keep everything the filter fitted (mu, e, rolling, mass ratios, offsets); the offsets at t_turn are V0's.
Ground-truth ball centre (scene frame): annotated centroid + the first-frame centroid->sphere-centre offset of from_seen
(c_ref_w - p_ref, held constant, NOT rotated by the annotated ball orientation), then to the scene frame; at the look's
first frame this equals the filter's observation. Pins: from_seen's own transform (rotated offset), as the observations.
    python pr2_run.py --point 0 --idx 0,5,10 --out $OO/probes/pr2/p0 [--variants V0,Va,Vb,Vc,Vd]
Outputs (new folders only): OUT/<V>/<item>.npz (position (N, K, 3), quaternion (N, K, 4), weight (N): the forecaster's
format), OUT/state/<item>.npz (ball state per member at t_turn before the switch, ground truth, pin errors),
OUT/_log_<pid-tag>.jsonl one line per recording.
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
import sys_replay as R               # noqa: E402  (run_args: the stored run's args, asserted)
from v3 import harness as H          # noqa: E402

OO = E.OO
STORED = ('/pscratch/sd/b/bobby/rfr_b/oov2/T1', '/pscratch/sd/b/bobby/rfr_b/deps', '/pscratch/sd/b/bobby/rfr_b/oov2/sys',
          '/pscratch/sd/b/bobby/rfr_b/oov2/T2', '/pscratch/sd/b/bobby/rfr_b/oov2/T3', '/pscratch/sd/b/bobby/rfr_b/oov2/TEST')
SCALE_S, SEED, N = 4.0, 0, 1000
VARIANTS = ('V0', 'Va', 'Vb', 'Vc', 'Vd')
FPS = 30.0


def dev():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def gt_state(s, g, scene):
    """ground truth at t_turn in the scene frame: ball centre (3,), ball velocity (3,), pins {body j: (pos_s, quat_s)}"""
    meta, z = H.load(s)
    assert '/train/' in s
    fr = [int(x) for x in meta['frames']]
    t_turn = int(np.asarray(g['frames'])[-1]); t = fr.index(t_turn)
    assert np.allclose(np.asarray(g['position']), z['position'][t - len(g['frames']) + 1:t + 1], equal_nan=True), 'seen != annotations'
    Rm = np.array(scene['R_scene_to_world']); o = np.array(scene['origin_world'])
    to_s = lambda p: (p - o) @ Rm
    fc = int(meta['first_contact_frame']) if meta.get('first_contact_frame') is not None else 10 ** 9
    out = dict(pins={}, t_turn_frame=t_turn, first_contact_frame=fc)
    for j, b in enumerate(scene['bodies']):
        k = b['column']
        if b['role'] == 'mover':
            use = [i for i in range(t - 2, t + 3) if 0 <= i < len(fr) and fr[i] < fc and z['valid'][i, k]]
            assert t in use, 'ball not valid at t_turn'
            off = b['c_ref_w'] - b['p_ref']
            C = np.array([to_s(z['position'][i, k] + off) for i in use])
            tt = np.array([fr[i] / FPS for i in use])
            X = np.c_[np.ones(len(use)), tt - tt.mean()]
            coef = np.linalg.lstsq(X, C, rcond=None)[0]
            out.update(ball_pos=C[use.index(t)], ball_vel=coef[1], ball_frames=[fr[i] for i in use], ball_j=j, ball_r=b['size'][0])
        elif b['role'] == 'object':
            ok = np.where(z['valid'][:t + 1, k])[0]
            if not len(ok):
                continue
            i = ok[-1]
            dR = FC._quat_to_R(z['quaternion'][i, k]) @ b['Rrel_ref'].T
            cw = z['position'][i, k] + dR @ (b['c_ref_w'] - b['p_ref'])
            out['pins'][j] = (to_s(cw), np.asarray(FC._R_to_quat((Rm.T @ dR @ Rm) @ b['Rb_ref_s']), float))
    return out


def forecast_variants(F, ens, times_seen, sigma_jit, frame_times, gt, variants):
    """forecast_t's loop (rng default_rng(seed + 1), same draws in member order) with one switch per variant."""
    scene0 = ens['scene0']; K = len(scene0['bodies'])
    movable = [k for k, b in enumerate(scene0['bodies']) if b['role'] != 'static']
    t_turn = float(times_seen[-1]); ft = np.asarray(frame_times, float)
    P_ = B.PRIOR; cid = lambda: F.w.cid
    m = gt['ball_j']; r = gt['ball_r']
    bvel = np.zeros((len(ens['U']), 3)); bpos = np.zeros((len(ens['U']), 3)); perr = np.full((len(ens['U']), K), np.nan)
    res = {v: ([], []) for v in variants if v != 'Vd'}

    def subst(ids, ball, pins):
        if ball:
            p_, q_ = pb.getBasePositionAndOrientation(ids[m], physicsClientId=cid())
            v_, _ = pb.getBaseVelocity(ids[m], physicsClientId=cid())
            vx, vy = float(gt['ball_vel'][0]), float(gt['ball_vel'][1])
            pb.resetBasePositionAndOrientation(ids[m], [float(gt['ball_pos'][0]), float(gt['ball_pos'][1]), p_[2]], q_, physicsClientId=cid())
            pb.resetBaseVelocity(ids[m], [vx, vy, v_[2]], [-vy / r, vx / r, 0.0], physicsClientId=cid())
        if pins:
            for j, (ps, qs) in gt['pins'].items():
                p_, q_ = pb.getBasePositionAndOrientation(ids[j], physicsClientId=cid())     # x, y only (pr2_control: the full
                pb.resetBasePositionAndOrientation(ids[j], [float(ps[0]), float(ps[1]), p_[2]], q_, physicsClientId=cid())  # annotated pose topples pins alone)
                pb.resetBaseVelocity(ids[j], [0, 0, 0], [0, 0, 0], physicsClientId=cid())

    rng = np.random.default_rng(SEED + 1)
    for i, u in enumerate(ens['U']):
        c = Fm.u_to_causes(u, K, ens['v_hat'])
        dmu, de = rng.normal(0, 0.1 * SCALE_S, 2)
        sj = np.broadcast_to(np.asarray(sigma_jit, float), (len(times_seen), K)).mean(0)
        jit = rng.normal(0, 1, (K, 3)) * (SCALE_S * sj)[:, None]; jit[:, 2] = 0
        for v in res:
            def apply(ids, c=c, dmu=dmu, de=de, jit=jit, v=v, i=i):
                if v == 'V0':                                    # state before the switch (diagnostics)
                    p_, _ = pb.getBasePositionAndOrientation(ids[m], physicsClientId=cid())
                    v_, _ = pb.getBaseVelocity(ids[m], physicsClientId=cid())
                    bpos[i], bvel[i] = p_, v_
                    for j, (ps, _) in gt['pins'].items():
                        perr[i, j] = np.linalg.norm(np.array(pb.getBasePositionAndOrientation(ids[j], physicsClientId=cid())[0]) - ps)
                mu = float(np.clip(c['mu'] + dmu, *P_['mu'])); e = float(np.clip(c['e'] + de, *P_['e']))
                assert B.SPLIT_FIXED is None
                pb.changeDynamics(0, -1, lateralFriction=mu, restitution=e, physicsClientId=cid())
                for k, uid in enumerate(ids):
                    pb.changeDynamics(uid, -1, lateralFriction=mu, restitution=e, physicsClientId=cid())
                    if k in movable:
                        p_, q_ = pb.getBasePositionAndOrientation(uid, physicsClientId=cid())
                        v_, w_ = pb.getBaseVelocity(uid, physicsClientId=cid())
                        pb.resetBasePositionAndOrientation(uid, (np.array(p_) + jit[k]).tolist(), q_, physicsClientId=cid())
                        pb.resetBaseVelocity(uid, v_, w_, physicsClientId=cid())
                subst(ids, v in ('Va', 'Vc'), v in ('Vb', 'Vc'))
            P, Q = F._run(scene0, c, ft, switch=(t_turn, apply))
            res[v][0].append(P); res[v][1].append(Q)
    out = {v: (np.array(a), np.array(b_)) for v, (a, b_) in res.items()}
    if 'Vd' in variants:
        w = np.asarray(ens['w'], float); w = w / w.sum()
        c = Fm.u_to_causes((w[:, None] * ens['U']).sum(0), K, ens['v_hat'])
        P, Q = F._run(scene0, c, ft, switch=(t_turn, lambda ids: subst(ids, True, True)))
        out['Vd'] = (P[None], Q[None])
    return out, dict(ball_pos=bpos, ball_vel=bvel, pin_err=perr)


def run_scene(s, it, point, outdir, variants):
    t0 = time.time()
    R.run_args(it, 'A0', point)
    g = dict(np.load(it['seen'], allow_pickle=True)); g['scene'] = ''      # as the stored run / sys_replay (OBJ1_VOTED is None)
    assert FC.OBJ1_VOTED is None and not B.PIN_PROPS_ON_CAPSULE and B.PIN_COM is None and B.PRIOR['rolling'] == (0.0, 0.02)
    res, why = FC.from_seen(g, pin_radius='belly90', ball_radius='const')
    assert res is not None, why
    scene, obs = res
    cols = [b['column'] for b in scene['bodies']]
    times, t_ret = FC._times(g, None)
    sigma = FC._sigma(g, None, len(cols), cols)
    F = FC.TimedFilter()
    ens = F.assimilate_t(scene, obs, times, sigma, N=N, seed=SEED, proposal=None, vhat='two')
    stored = np.load(it['A0'])
    wdiff = float(np.abs(ens['w'] - stored['weight']).max())
    t_as = time.time() - t0
    frames = np.asarray(g['frames']); ret_frame = int(g['t_return_frame'])
    after = np.arange(frames[-1] + 1, ret_frame + 1)
    t_after = times[-1] + (after - frames[-1]) * ((t_ret - times[-1]) / max(ret_frame - frames[-1], 1))
    ft = np.concatenate([times, t_after])
    gt = gt_state(s, g, scene)
    out, st = forecast_variants(F, ens, times, sigma, ft, gt, variants)
    Korig = len(np.asarray(g['object_ids']))
    P_in, Q_in, V_in = np.asarray(g['position'], float), np.asarray(g['quaternion'], float), np.asarray(g['valid'], bool)
    log = dict(scene=s, item=it['item'], max_assim_weight_diff_vs_stored=wdiff, assim_s=round(t_as, 1))
    for v, (Ps, Qs) in out.items():
        pw, qw = FC.to_contract(scene, Ps, Qs)
        n = len(Ps)
        posK = np.full((n, Korig, 3), np.nan); quatK = np.full((n, Korig, 4), np.nan)
        for c in range(Korig):
            if c not in cols and V_in[:, c].any():
                i = int(np.nonzero(V_in[:, c])[0][-1]); posK[:, c] = P_in[i, c]; quatK[:, c] = Q_in[i, c]
        for j, c in enumerate(cols):
            posK[:, c] = pw[:, -1, j]; quatK[:, c] = qw[:, -1, j]
        w = np.asarray(ens['w'], float) if v != 'Vd' else np.array([1.0])
        os.makedirs(outdir + '/' + v, exist_ok=True)
        np.savez_compressed(outdir + '/%s/%s.npz' % (v, it['item']), position=posK, quaternion=quatK, weight=w)
        if v == 'V0':
            sp, sq = stored['position'], stored['quaternion']
            log['V0_max_abs_pos_diff_vs_stored'] = float(np.nanmax(np.abs(posK - sp)))
            log['V0_max_abs_quat_diff_vs_stored'] = float(np.nanmax(np.abs(quatK - sq)))
            log['V0_nan_pattern_equal'] = bool((np.isnan(posK) == np.isnan(sp)).all())
    os.makedirs(outdir + '/state', exist_ok=True)
    m = gt['ball_j']
    np.savez_compressed(outdir + '/state/%s.npz' % it['item'], member_ball_pos=st['ball_pos'], member_ball_vel=st['ball_vel'],
                        member_pin_pos_err=st['pin_err'], weight=np.asarray(ens['w'], float), gt_ball_pos=gt['ball_pos'],
                        gt_ball_vel=gt['ball_vel'], gt_ball_frames=np.array(gt['ball_frames']), t_turn_frame=gt['t_turn_frame'],
                        first_contact_frame=gt['first_contact_frame'], v_hat=ens['v_hat'], pin_bodies=np.array(sorted(gt['pins'])),
                        ball_body=m, R_scene_to_world=np.array(scene['R_scene_to_world']))
    log.update(seconds=round(time.time() - t0, 1), variants=list(out), gt_ball_frames=gt['ball_frames'], n_pins_gt=len(gt['pins']))
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, default=0, choices=[0, 2]); ap.add_argument('--idx', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--variants', default=','.join(VARIANTS)); ap.add_argument('--tag', default='a')
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    assert not any(out == x or out.startswith(x + '/') for x in STORED), out
    assert out.startswith(OO + '/probes/pr2/')
    variants = a.variants.split(',')
    assert variants[0] == 'V0'
    its = E.items_for(a.point); d = dev(); assert set(d) == set(its)
    os.makedirs(out, exist_ok=True)
    for i in [int(x) for x in a.idx.split(',')]:
        s = d[i]; it = its[s]
        if all(os.path.exists(out + '/%s/%s.npz' % (v, it['item'])) for v in variants) and os.path.exists(out + '/state/%s.npz' % it['item']):
            print('skip (done)', i, s, flush=True); continue
        try:
            lg = run_scene(s, it, a.point, out, variants)
        except Exception as ex:                      # one bad recording must not stop the batch; logged, rerun = same command
            import traceback
            lg = dict(scene=s, item=it['item'], status='ERROR', error=repr(ex), tb=traceback.format_exc()[-600:])
        lg['dev_index'] = i; lg['point'] = a.point; lg['time'] = time.strftime('%F %T')
        with open(out + '/_log_%s.jsonl' % a.tag, 'a') as fh:
            fh.write(json.dumps(lg) + '\n')
        print(json.dumps(lg), flush=True)


if __name__ == '__main__':
    main()
