"""A0FIX golden check (task card A5 step 2). Pass rule fixed before running: for dev recordings 0, 60, 120 (sorted
T3/readout_real.json 'frames') at +0 and +2, re-run the forecaster (A0FIX = the stored run's args, read from its
_forecaster_log.json and asserted) with the backend redirected by a0fix_backend.py; PASS iff every member's final
pose agrees with the stored A0FIX member to 1e-6 m (position) and 1e-6 (quaternion components, sign-aligned) for all objects.
Reads the stored run's own seen dir (T1/runs_u/basefix_p<k>/<scene>/seen); writes ONLY under oov2/a0fix_restore/golden/.
    python a0fix_golden.py run --jobs 0:2,60:0          # index:point pairs, one process
    python a0fix_golden.py compare                       # -> a0fix_restore/golden/golden_check.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse, json, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a0fix_backend as AB           # noqa: E402  (must come before forecaster is used)
import forecaster as FC              # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
GOUT = OO + '/a0fix_restore/golden'
IDX = (0, 60, 120)
POINTS = (0, 2)
WANT = dict(method='A0', N=1000, scale_s=4.0, seed=0, pin_radius='belly90', ball_radius='const', vhat='two', fps=None, sigma=None,
            sigma_mover=None, proposal=None, objects=None, fixed_pins=True, rolling_max=0.002, split_fixed=None, mass_shared=None)


def dev():
    d = sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])
    assert len(d) == 126 and all('/train/' in s for s in d)
    return d


def stored_dir(scene, point):
    return OO + '/T1/runs_u/basefix_p%d/%s' % (point, scene.replace('/', '__'))


def argv_from_log(scene, point, out):
    a = json.load(open(stored_dir(scene, point) + '/forecasts/A0FIX/_forecaster_log.json'))['args']
    for k, v in WANT.items():
        assert a.get(k) == v, (scene, point, k, a.get(k), v)
    return ['--method', a['method'], '--N', str(a['N']), '--scale-s', repr(a['scale_s']), '--seed', str(a['seed']),
            '--pin-radius', a['pin_radius'], '--ball-radius', a['ball_radius'], '--vhat', a['vhat'],
            '--fixed-pins', '--rolling-max', repr(a['rolling_max']), '--procs', '1',
            '--seen', stored_dir(scene, point) + '/seen', '--out', out]


def cmd_run(a):
    d = dev()
    for job in a.jobs.split(','):
        i, k = (int(x) for x in job.split(':'))
        s = d[i]
        out = GOUT + '/p%d/%s' % (k, s.replace('/', '__'))
        assert out.startswith(GOUT) and not os.path.exists(out + '/_forecaster_log.json'), out
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        FC.main(argv_from_log(s, k, out))
        print('golden', i, k, s, '%.0f s' % (time.time() - t0), flush=True)


def tilt_deg(q0, q):
    def up(q_):
        x, y, z, w = np.moveaxis(np.asarray(q_, float), -1, 0)
        return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    return np.degrees(np.arccos(np.clip(np.sum(up(q0) * up(q), -1), -1, 1)))


def outcomes(seen_file, P, Q):
    """per member and object: moved (> 2 cm or tilt > 45 deg) and fell (tilt > 45 deg) vs the last valid look pose"""
    g = np.load(seen_file, allow_pickle=True)
    Pi, Qi, Vi = np.asarray(g['position'], float), np.asarray(g['quaternion'], float), np.asarray(g['valid'], bool)
    K = Pi.shape[1]; p0 = np.full((K, 3), np.nan); q0 = np.full((K, 4), np.nan)
    for c in range(K):
        if Vi[:, c].any():
            j = int(np.nonzero(Vi[:, c])[0][-1]); p0[c], q0[c] = Pi[j, c], Qi[j, c]
    disp = np.linalg.norm(P - p0, axis=-1); tl = tilt_deg(q0, Q)
    fell = tl > 45.0; moved = (disp > 0.02) | fell
    return moved, fell, np.isfinite(disp) & np.isfinite(tl)


def cmd_compare(a):
    d = dev(); res = {}; allpass = True
    for i in IDX:
        for k in POINTS:
            s = d[i]; sd = stored_dir(s, k); item = json.load(open(sd + '/seen/index.json'))['items'][0]
            out = GOUT + '/p%d/%s' % (k, s.replace('/', '__'))
            lg = json.load(open(out + '/_forecaster_log.json'))['items'][0]
            st = np.load(OO + '/T1/rows/A0FIX/p%d/%s.npz' % (k, item['item'])); nw = np.load(out + '/%s.npz' % item['item'])
            SP, SQ, NP, NQ = st['position'], st['quaternion'], nw['position'], nw['quaternion']
            ok = np.isfinite(SP).all(-1) & np.isfinite(NP).all(-1)
            nan_same = bool(np.array_equal(np.isfinite(SP).all(-1), np.isfinite(NP).all(-1)))
            dp = np.where(ok, np.abs(NP - SP).max(-1), 0.0)
            sgn = np.where(np.sum(NQ * SQ, -1, keepdims=True) < 0, -1.0, 1.0)
            dq = np.where(ok, np.abs(NQ * sgn - SQ).max(-1), 0.0)
            mem_ok = (dp <= 1e-6).all(-1) & (dq <= 1e-6).all(-1)
            sm, sf, sv = outcomes(sd + '/seen/' + item['file'], SP, SQ)
            nm, nf, nv = outcomes(sd + '/seen/' + item['file'], NP, NQ)
            v = sv & nv
            r = dict(scene=s, item=item['item'], status=lg['status'], seconds=lg.get('seconds'), assim=lg.get('assim'),
                     n_members=int(len(SP)), same_shape=SP.shape == NP.shape, same_nan_pattern=nan_same,
                     max_pos_diff_m=float(dp.max()), max_quat_diff=float(dq.max()),
                     max_weight_diff=float(np.abs(st['weight'] - nw['weight']).max()),
                     share_members_agree=float(mem_ok.mean()),
                     moved_agree_share=float((sm == nm)[v].mean()), fell_agree_share=float((sf == nf)[v].mean()),
                     PASS=bool(lg['status'] == 'ok' and SP.shape == NP.shape and nan_same and mem_ok.all()))
            allpass &= r['PASS']; res['%d_p%d' % (i, k)] = r
            print(json.dumps(r), flush=True)
    json.dump(dict(rule='every member final pose: |dpos| <= 1e-6 m and |dquat| <= 1e-6 (sign-aligned), all objects',
                   PASS=bool(allpass), rows=res), open(GOUT + '/golden_check.json', 'w'), indent=1)
    print('A0FIX GOLDEN', 'PASS' if allpass else 'FAIL')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['run', 'compare']); ap.add_argument('--jobs', default='')
    a = ap.parse_args()
    {'run': cmd_run, 'compare': cmd_compare}[a.cmd](a)
