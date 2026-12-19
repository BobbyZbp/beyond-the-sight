"""DK1 (cards/DK1_renderer_demo_kit_v1.md) step 1a: full trajectories of the SYS-M futures (decision C29) and of NAIVE sample 0, by
exact replay with code/sys_replay.py (imported, unchanged; same check: FAILED unless the replayed end state is within 1 mm / 1 deg of
the stored member). SYS-M future 1 = SYS sample 0 (asserted: same member index). Teacher A0 for both (belief3/SYS and sys/naive
are A0 members). One assimilation per (recording, point); members rolled out = SYS-M 1-4 + NAIVE sample 0.
Writes only new files: demo/dk1/traj/p{k}/<item>_traj.npz (rows 0-3 = SYS-M futures 1-4, row 4 = NAIVE s0) and
demo/dk1/traj/_replay_log_dk1.json.
    python dk1_replay.py --point 0|2 --scenes scene_00001,scene_00008
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '2'
import argparse, json, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys_replay as R  # noqa: E402

OO = R.OO
TD = OO + '/demo/dk1/traj'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--point', type=int, required=True, choices=[0, 2]); ap.add_argument('--scenes', required=True)
    a = ap.parse_args(); k = a.point
    R.set_teacher('A0', k)
    its = R.E.items_for(k)
    os.makedirs(TD + '/p%d' % k, exist_ok=True)
    for s in a.scenes.split(','):
        sc = s if '/' in s else 'bowling/train/' + s
        it = its[sc]
        out = TD + '/p%d/%s_traj.npz' % (k, it['item'])
        if os.path.exists(out):
            print('exists', out); continue
        R.run_args(it, 'A0', k)
        zm = np.load(OO + '/sys/belief3/SYSM/p%d/%s_K4.npz' % (k, it['item']))
        zs = np.load(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, it['item']))
        zn = np.load(OO + '/sys/naive/p%d/%s_K4.npz' % (k, it['item']))
        assert int(zm['member_index'][0]) == int(zs['member_index'][0]), 'SYS-M future 1 != SYS sample 0'
        members = np.r_[np.asarray(zm['member_index'], int), int(zn['member_index'][0])]
        stored = np.load(it['A0'])
        assert np.allclose(zm['position'], stored['position'][members[:4]], equal_nan=True)
        assert np.allclose(zn['position'][0], stored['position'][members[4]], equal_nan=True)
        r = R.replay_item(it, 'A0', k, members, a)
        good = r['dpos'] < 1e-3 and r['dang'] < 1.0
        if good:
            tmp = out[:-4] + '.tmp.npz'
            np.savez_compressed(tmp, position=r['Pout'], quaternion=r['Qout'], frames=r['frames'], frame_times_s=r['ft'],
                                member_index=members, rows=np.array(['SYSM_f1', 'SYSM_f2', 'SYSM_f3', 'SYSM_f4', 'NAIVE_s0']), teacher='A0',
                                check_max_end_pos_diff_m=r['dpos'], check_max_end_angle_diff_deg=r['dang'],
                                check_max_assim_weight_diff=r['wdiff'], note='DK1 exact replay (sys_replay.replay_item); frames t_turn..t_return')
            os.replace(tmp, out)
        lf = TD + '/_replay_log_dk1_p%d.json' % k
        log = json.load(open(lf)) if os.path.exists(lf) else {}
        log[it['item']] = dict(scene=sc, status='OK' if good else 'FAILED', max_end_pos_diff_m=r['dpos'], max_end_angle_diff_deg=r['dang'],
                               max_assim_weight_diff=r['wdiff'], seconds=round(r['seconds'], 1), n_frames=r['n_frames'],
                               members=members.tolist(), written=time.strftime('%F %T'))
        json.dump(log, open(lf, 'w'), indent=0)
        print(k, sc, log[it['item']]['status'], 'dpos %.1e dang %.1e %.0fs frames %d' % (r['dpos'], r['dang'], r['seconds'], r['n_frames']), flush=True)


if __name__ == '__main__':
    main()
