"""T1 variants as ONE CPU queue of (variant, recording) units, shared by every job that carries CPU riders (CORRECTION 3 item 3).
- One unit = one variant on one recording at +8: its own harness run dir (prepare with that one scene), its own forecast.
  So no item runs twice and no two processes write one item.
- Claim by atomic rename (os.rename) into claimed/<job>_<host>_<lane>/; a unit is claimed only if its estimated time fits the
  job's time left (estimate = factor x the item's seconds in the official N1000 run x 1.5).
- Resumable per item: a unit whose forecast passed the harness checks is done; an interrupted one is recovered and redone.
- Units held by a job that is no longer in `squeue --me` go back to todo (at every claim, and with `requeue`).
- Queue order: T1c (A0N4000) first, then T1a (A0FIX), then T1b (A0FPS16, A0FPS20); inside a variant, longest first.
  python t1_units.py init [--quick]            login node, once: writes T1/cpuq/todo/
  python t1_units.py requeue [--quick]
  python t1_units.py lane --tag JOB_HOST_L --end EPOCH [--quick]
  python t1_units.py collect [--quick]         variant with all 126 passed -> T1/rows/<M>/p8/<item>.npz (links), assim.json, COMPLETE
  python t1_units.py status [--quick]
No Slurm submission here (A4). --quick: N 20, 1 recording per variant, into T1/_quick_u (login-node test).
Points (added 2026-12-09 21:31 ET for METHOD_RULES M2): `init --points 0,2 --queue cpuq_p02` writes +0/+2 units to a SEPARATE queue
(lanes started before this change read only cpuq and run +8). A unit without 'point' is +8. Run dirs of +8 are unchanged
(runs_u/<base>/<scene>); other points use runs_u/<base>_p<k>/<scene>; rows go to T1/rows/<M>/p<k> (assim_p<k>.json).
"""
import argparse, glob, json, os, socket, subprocess, sys, time

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
WT = '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0'
FORE = '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/setup/gs_physics/forecaster.py'
RC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE'
PY = '/pscratch/sd/b/bobby/rfr_b/env/rfr/bin/python'
REG = ['--method', 'A0', '--N', '1000', '--scale-s', '4', '--pin-radius', 'belly90', '--ball-radius', 'const']
# name, base (prepare recipe), forecaster args, cost factor vs the official N1000 run
VARIANTS = [('A0N4000', 'base', ['--method', 'A0', '--N', '4000', '--scale-s', '4', '--pin-radius', 'belly90', '--ball-radius', 'const'], 4.0),
            ('A0FIX', 'basefix', REG + ['--fixed-pins', '--rolling-max', '0.002'], 1.0),
            ('A0FPS16', 'fps16', REG, 1.0),
            ('A0FPS20', 'fps20', REG, 1.0)]
FPS = {'base': 30, 'basefix': 30, 'fps16': 16, 'fps20': 20}


def root(quick):
    return OO + ('/T1/_quick_u' if quick else '/T1')


def official(point=8):
    """scene -> (piece index, item name, N1000 seconds, scene entry of the piece file)"""
    out = {}
    for i in range(16):
        pf = json.load(open('%s/pieces/curve_piece_%02d.json' % (RC, i)))
        lg = json.load(open('%s/run_p%d_piece%02d/forecasts/A0/_forecaster_log.json' % (RC, point, i)))
        sec = {it['item']: it['seconds'] for it in lg['items']}
        for s, ent in pf['sequences'].items():
            item = s.replace('/', '__') + '__L%d' % (3 + point)
            out[s] = (i, item, sec[item], ent)
    assert len(out) == 126
    return out


def cmd_init(a):
    R = root(a.quick); q = R + '/' + a.queue + '/todo'
    os.makedirs(q, exist_ok=True); os.makedirs(R + '/cpuq/scenes', exist_ok=True)
    n, est = 0, 0.0
    for point in [int(x) for x in a.points.split(',')]:
        O = official(point)
        scenes = sorted(O, key=lambda s: -O[s][2])
        if a.quick:
            scenes = sorted(O, key=lambda s: O[s][2])[:1]          # the cheapest recording
        for vi, (M, base, args, fac) in enumerate(VARIANTS):
            if a.variants and M not in a.variants.split(','):
                continue
            for r, s in enumerate(scenes):
                i, item, sec, ent = O[s]
                sf = '%s/cpuq/scenes/%s.json' % (R, s.replace('/', '__'))
                if not os.path.exists(sf):
                    json.dump(dict(rule='one recording of CANDIDATE curve piece %02d (oov2 T1 unit)' % i, n=1, sequences={s: ent}), open(sf, 'w'), indent=1)
                u = dict(variant=M, base=base, scene=s, item=item, piece=i, n1000_seconds=sec, factor=fac if not a.quick else 0.02, scenes_file=sf, point=point)
                pre = '' if point == 8 else 'p%d_' % point
                json.dump(u, open('%s/%s%d_%03d_%s__%s.json' % (q, pre, vi, r, M, s.split('/')[-1]), 'w'))
                n += 1; est += sec * u['factor']
    print('units', n, 'in', q, 'estimated core-hours %.1f' % (est / 3600))


def live_jobs():
    try:
        return set(subprocess.run(['squeue', '--me', '-h', '-o', '%i'], capture_output=True, text=True, timeout=60).stdout.split())
    except Exception:
        return None


def cmd_requeue(a, quiet=False):
    R = root(a.quick); cl = R + '/' + a.queue + '/claimed'
    live = live_jobs()
    if live is None or not os.path.isdir(cl):
        return 0
    n = 0
    for tag in os.listdir(cl):
        job = tag.split('_')[0]
        if job in live or (job == os.environ.get('SLURM_JOB_ID', '-')):
            continue
        if job.startswith('local') and not a.quick:
            continue
        for f in os.listdir(os.path.join(cl, tag)):
            try:
                os.rename(os.path.join(cl, tag, f), os.path.join(R, a.queue, 'todo', f)); n += 1
            except FileNotFoundError:
                pass
    if n and not quiet:
        print('requeued', n)
    return n


def run_dir(R, u):
    p = u.get('point', 8)
    return '%s/runs_u/%s%s/%s' % (R, u['base'], '' if p == 8 else '_p%d' % p, u['scene'].replace('/', '__'))


def passed(R, u):
    f = run_dir(R, u) + '/forecast_%s.json' % u['variant']
    try:
        return json.load(open(f))['checks']['pass']
    except Exception:
        return False


def run_unit(R, u, log):
    """prepare (once per base and recording), golden check, forecast; True when the harness checks pass"""
    env = dict(os.environ, PYTHONPATH=WT, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    rd = run_dir(R, u); M = u['variant']
    os.makedirs(os.path.dirname(rd), exist_ok=True)
    if not os.path.exists(rd + '/prepare.json'):
        cmd = [PY, '-m', 'v3.harness', 'prepare', '--tturn', RC + '/tturn_candidate.json', '--run', rd, '--scenes', u['scenes_file'],
               '--ls', str(3 + u.get('point', 8)), '--offset', str(u.get('point', 8)), '--sigma-mover', '0.00694', '--fps', str(FPS[u['base']])]
        if subprocess.run(cmd, cwd=WT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode != 0:
            return False, 'prepare failed'
    if u['base'] in ('base', 'basefix'):              # golden check: this item's seen file is byte-identical to the official run's
        mine = json.load(open(rd + '/prepare.json'))['seen_manifest']
        off = json.load(open('%s/run_p%d_piece%02d/prepare.json' % (RC, u.get('point', 8), u['piece'])))['seen_manifest']
        keys = [k for k in mine if k.startswith(u['item'].rsplit('__L', 1)[0] + '__')]
        if not keys or any(mine[k] != off.get(k) for k in keys):
            return False, 'GOLDEN seen mismatch'
    if passed(R, u):
        return True, 'already passed'
    if os.path.exists(rd + '/forecast_%s.json' % M):                  # a failed earlier attempt: keep it aside, never delete
        os.rename(rd + '/forecast_%s.json' % M, rd + '/_void_forecast_%s_%s.json' % (M, time.strftime('%H%M%S')))
    if os.path.isdir(rd + '/forecasts/' + M):                         # interrupted: let the harness recover the barrier, keep aside
        subprocess.run([PY, '-m', 'v3.harness', 'recover', '--run', rd], cwd=WT, env=env, stdout=log, stderr=subprocess.STDOUT)
        os.rename(rd + '/forecasts/' + M, rd + '/forecasts/_interrupted_%s_%s' % (M, time.strftime('%H%M%S')))
    args = list(dict((v[0], v[2]) for v in VARIANTS)[M])
    if u['factor'] < 0.1:                                             # quick: tiny N
        args = [x if x not in ('1000', '4000') else '20' for x in args]
    cmd = [PY, '-m', 'v3.harness', 'forecast', '--run', rd, '--method', M, '--', PY, FORE] + args + ['--procs', '1']
    t0 = time.time()
    subprocess.run(cmd, cwd=WT, env=env, stdout=log, stderr=subprocess.STDOUT)
    log.write(('%s %s wall %.0f s %s\n' % (M, u['scene'], time.time() - t0, socket.gethostname())).encode()); log.flush()
    return passed(R, u), 'forecast checks'


def cmd_lane(a):
    R = root(a.quick); q = R + '/' + a.queue
    cl = '%s/claimed/%s' % (q, a.tag); os.makedirs(cl, exist_ok=True)
    for d in ('done', 'failed'):
        os.makedirs(q + '/' + d, exist_ok=True)
    os.makedirs(R + '/logs_u', exist_ok=True)
    log = open('%s/logs_u/lane_%s%s.log' % (R, a.tag, '' if a.queue == 'cpuq' else '_' + a.queue), 'ab')
    while True:
        cmd_requeue(a, quiet=True)
        got = None
        for f in sorted(os.listdir(q + '/todo')):
            try:
                u = json.load(open(q + '/todo/' + f))
            except (FileNotFoundError, ValueError):
                continue
            est = u['n1000_seconds'] * u['factor'] * 1.5
            if a.end and time.time() + est > a.end:
                continue
            try:
                os.rename(q + '/todo/' + f, cl + '/' + f); got = (f, u); break
            except FileNotFoundError:
                continue
        if got is None:
            break
        f, u = got
        try:
            ok, why = run_unit(R, u, log)
        except Exception as e:
            ok, why = False, 'exception %r' % e
        if ok:
            os.rename(cl + '/' + f, q + '/done/' + f)
        else:
            open(q + '/failed/' + f + '.why', 'w').write(why + '\n')
            os.rename(cl + '/' + f, q + '/failed/' + f)
        log.write(('unit %s %s\n' % (f, 'PASS' if ok else 'FAIL: ' + why)).encode()); log.flush()
    cmd_collect(a)


def cmd_collect(a):
    R = root(a.quick)
    need = 1 if a.quick else 126
    for M, base, point in [(v[0], v[1] + ('' if k == 8 else '_p%d' % k), k) for v in VARIANTS for k in (8, 0, 2)]:
        D = '%s/rows/%s/p%d' % (R, M, point)
        if os.path.exists(D + '/COMPLETE'):
            continue
        dirs = sorted(glob.glob('%s/runs_u/%s/*' % (R, base)))
        okd = [d for d in dirs if os.path.exists(d + '/forecast_%s.json' % M) and json.load(open(d + '/forecast_%s.json' % M))['checks']['pass']]
        if len(okd) < need:
            continue
        os.makedirs(D, exist_ok=True)
        assim = {}
        for d in okd:
            fd = d + '/forecasts/' + M
            for fn in os.listdir(fd):
                if fn.endswith('.npz') and not os.path.exists(D + '/' + fn):
                    os.symlink(fd + '/' + fn, D + '/' + fn)
            for it in json.load(open(fd + '/_forecaster_log.json'))['items']:
                assim[it['item']] = dict(status=it['status'], seconds=it.get('seconds'), **(it.get('assim') or {}))
        if len(assim) < need:
            continue
        json.dump(assim, open('%s/rows/%s/assim%s.json' % (R, M, '' if point == 8 else '_p%d' % point), 'w'), indent=0)
        open(D + '/COMPLETE', 'w').write('%d items\n' % len(assim))
        print('collected', M, 'p%d' % point, len(assim))


def cmd_status(a):
    q = root(a.quick) + '/' + a.queue
    for d in ('todo', 'done', 'failed'):
        fs = os.listdir(q + '/' + d) if os.path.isdir(q + '/' + d) else []
        print(d, len([f for f in fs if f.endswith('.json')]))
    if os.path.isdir(q + '/claimed'):
        print('claimed', sum(len(os.listdir(q + '/claimed/' + t)) for t in os.listdir(q + '/claimed')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['init', 'requeue', 'lane', 'collect', 'status'])
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--tag', default='local_%s_0' % socket.gethostname())
    ap.add_argument('--end', type=float, default=0)
    ap.add_argument('--queue', default='cpuq'); ap.add_argument('--points', default='8'); ap.add_argument('--variants', default='')
    a = ap.parse_args()
    dict(init=cmd_init, requeue=cmd_requeue, lane=cmd_lane, collect=cmd_collect, status=cmd_status)[a.cmd](a)


if __name__ == '__main__':
    main()
