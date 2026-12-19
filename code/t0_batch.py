"""T0 Part 1 (cards/T0_renderer_tier0.md): END states at t_return of the belief samples, drawn by the scene-memory film renderer
(the G2 path, methods/renderer_notes.md), for all 126 dev recordings at +0, +2, +8. CPU only.

Per unit (recording, point): the memory is written ONCE with frames up to the point's look end only (the last frame of the seen
file of that point: +0 look 3, +2 look 5, +8 look 11; never poses_late), then 1 + 16 pictures are drawn at camera / t_return of
T3/readout_real.json:  GT (converted labels at t_return), SYS, SYS-C, NOGATE (sys/belief2/<ROW>/p{k}/<item>_K4.npz) and NAIVE
(sys/naive/p{k}/<item>_K4.npz), 4 samples each.
Conventions (checked 2026-12-11 on 00001 and 00151, all points): the seen/sealed/sample files use the converted labels' object order
(object_ids 1..n) and frame (seen last frame and sealed return pose equal the converted position exactly; quaternion x,y,z,w).
Film draws pose(t_return) @ inv(label pose at the look end), so sample poses go in as they are. All 4 x 126 x 3 x 4 sample files
are finite; an object with no label pose at the look end has no reference and is drawn where the memory saw it (logged).

    python t0_batch.py plan                         -> sys/t0/jobs.json (12 demo recordings at +0/+2 first, rest +0/+2, then +8)
    python t0_batch.py work --nproc N [--end EPOCH] -> N single-thread worker processes; each unit runs in its own child process
    python t0_batch.py unit <scene> <point> [<unit name>] -> one unit (called by work; name = done marker, default the jobs.json name)
    python t0_batch.py work --nproc N [--end EPOCH] --plans jobs_a0.json --first scene_00001,... [--defer-busy]
        -> T0c ordered work: only these plans, units of the --first recordings (+0/+2) first, then plan order; --defer-busy
           defers an a0 unit until its jobs.json unit is done (that unit draws all rows itself)
Claims: sys/t0/claims/<unit> made by os.mkdir (atomic on one file system, also across nodes); done: sys/t0/done/<unit>.json; failed:
sys/t0/failed/<unit>.txt. Pictures are written to a .tmp name and renamed (a picture that exists is complete and is skipped).
A claim whose owner (host, pid) is dead on THIS host is moved to claims_released/ and taken over; claims from other hosts are never\ntouched (a dead claim from another node: move its folder to claims_released/ by hand). A failed unit stays in failed/ (not retried).
Progress: sys/t0/progress.log. sys/t0/FINISHED when every unit is done.
"""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
T0 = OO + '/sys/t0'
CODE = OO + '/code'
ROWS = {'SYS': OO + '/sys/belief2/SYS', 'SYS-C': OO + '/sys/belief2/SYS-C', 'NOGATE': OO + '/sys/belief2/NOGATE', 'NAIVE': OO + '/sys/naive',
        'SYS_A0': OO + '/sys/belief3/SYS', 'SYSC_A0': OO + '/sys/belief3/SYS-C'}
# T0b (decision C13, 2026-12-12): folders SYS, SYS-C, NOGATE are the rows SYSFIX, SYSFIX-C, NOGATEFIX (sys/t0/ROWS.md); SYS_A0 and
# SYSC_A0 (belief3) were added. Units of jobs.json started after this change draw all 6 rows; jobs_a0.json (second plan, names
# <unit>__a0, own claims/done) re-runs every unit so the 8 new pictures are drawn where missing (existing pictures are skipped;
# a unit with nothing missing ends without building the memory).
PLANS = ('jobs.json', 'jobs_a0.json')
POINTS = (0, 2, 8)
LOOK = {0: 3, 2: 5, 8: 11}
PY = B + '/env/rfr/bin/python'


def dev_list():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def demo12():
    s = dev_list()
    return [s[i] for i in range(0, 120, 10)]


def uname(sc, p):
    return '%s__p%d' % (sc.replace('/', '__'), p)


def log(msg):
    with open(T0 + '/progress.log', 'a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')


def cmd_plan():
    Path(T0).mkdir(parents=True, exist_ok=True)
    d12 = demo12(); rest = [s for s in dev_list() if s not in d12]
    units = [(s, p) for s in d12 for p in (0, 2)] + [(s, p) for s in rest for p in (0, 2)] + [(s, 8) for s in d12 + rest]
    p = Path(T0 + '/jobs.json')
    if p.exists():
        sys.exit('jobs.json exists; not overwritten')
    json.dump(dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), units=[dict(scene=s, point=k, name=uname(s, k)) for s, k in units]),
              open(p, 'w'), indent=0)
    print(len(units), 'units')


def item_paths(sc, p):
    sys.path.insert(0, CODE); sys.path.insert(0, B + '/deps/code/rfr-v2-stage0')
    import egb as E
    return E.items_for(p)[sc]


def out_path(row, p, s, sc, cam, tr):
    return Path(T0) / row / ('p%d' % p) / ('s%d' % s) / sc.replace('/', '__') / str(cam) / ('%05d.png' % tr)


def cmd_unit(sc, p, name=None):
    """name: the plan's unit name for the done marker (T0c: a jobs_a0 unit writes done/<unit>__a0.json; default = jobs.json name)."""
    p = int(p)
    t_start = time.time()
    it = item_paths(sc, p)
    g = np.load(it['seen']); look = [int(f) for f in g['frames']]
    assert len(look) == LOOK[p], (sc, p, look)
    tt = look[-1]
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames'][sc]
    cam, tr = rr['camera'], int(rr['t_return'])
    z = np.load('%s/data/gs_physics/converted/%s.npz' % (B, sc)); frames = [int(f) for f in z['frames']]; oids = [int(o) for o in z['object_ids']]
    assert [int(o) for o in g['object_ids']] == oids
    P, Q, V = z['position'], z['quaternion'], z['valid']
    i0, i1 = frames.index(tt), frames.index(tr)
    # minimal export for this point: turn = the point's look end
    short = sc.split('/')[-1]
    ed = Path(T0) / '_export' / ('p%d' % p) / short; (ed / 'look').mkdir(parents=True, exist_ok=True)
    pose = lambda i: [[*map(float, P[i, k]), *map(float, Q[i, k])] if bool(V[i, k]) else None for k in range(len(oids))]
    json.dump(dict(scene=sc, camera_A=cam, note='T0 minimal export (code/t0_batch.py); turn = look end of point +%d' % p),
              open(ed / 'scene.json', 'w'), indent=1)
    json.dump(dict(t_turn=tt, t_return=tr, look=look, point=p), open(ed / 'look' / 'turn.json', 'w'), indent=1)
    json.dump(dict(frames=[tt, tr], object_ids=oids, pose=[pose(i0), pose(i1)], what='converted labels'), open(ed / 'look' / 'true.json', 'w'))
    stub = Path(T0) / '_assets_stub' / ('scene_' + short[-5:]) / '1'; stub.mkdir(parents=True, exist_ok=True)
    if not (stub / 'asset.json').exists():
        json.dump(dict(object_id=1, kind='pin', note='T0 stub: type override only; no texture'), open(stub / 'asset.json', 'w'))
    # jobs: GT + 4 rows x 4 samples
    jobs = [('GT', 0, {oids[k]: pose(i1)[k] for k in range(len(oids))})]
    for row, d in ROWS.items():
        f = np.load('%s/p%d/%s_K4.npz' % (d, p, it['item']))
        assert f['position'].shape[:2] == (4, len(oids)), f['position'].shape
        for s in range(4):
            jobs.append((row, s, {oids[k]: [*map(float, f['position'][s, k]), *map(float, f['quaternion'][s, k])] for k in range(len(oids))}))
    todo = [j for j in jobs if not out_path(j[0], p, j[1], sc, cam, tr).exists()]
    no_ref = [oids[k] for k in range(len(oids)) if not V[i0, k]]
    if todo:
        sys.path.insert(0, CODE)
        import g2_render_gt as G2R
        G2R.set_env(sc)
        os.environ['RFR_SM_ASSETS'] = str(stub.parent)
        from rfr.gen3c_bridge import r_film
        from PIL import Image
        t0 = time.time(); F = r_film.Film(str(ed), 'look'); t_init = time.time() - t0
        times = []
        for row, s, poses in todo:
            o = out_path(row, p, s, sc, cam, tr); o.parent.mkdir(parents=True, exist_ok=True)
            t1 = time.time(); img, seen, obj = F.draw(poses, cam); times.append(round(time.time() - t1, 2))
            tmp = o.with_name(o.stem + '.tmp.png'); Image.fromarray(img).save(tmp)
            Image.fromarray((seen * 255).astype(np.uint8)).save(o.with_name(o.stem + '_seen.png'))
            os.replace(tmp, o)
    else:
        t_init, times = 0.0, []
    rec = dict(scene=sc, point=p, look=look, t_turn_memory=tt, t_return=tr, camera=cam, drawn=len(todo), init_s=round(t_init, 2),
               draw_s=times, total_s=round(time.time() - t_start, 1), objects_without_label_at_look_end=no_ref,
               host=socket.gethostname(), finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    Path(T0 + '/done').mkdir(exist_ok=True)
    dn = name or uname(sc, p); rec['unit'] = dn
    tmp = Path(T0) / 'done' / (dn + '.json.tmp'); json.dump(rec, open(tmp, 'w'), indent=1)
    os.replace(tmp, Path(T0) / 'done' / (dn + '.json'))


def alive(pid):
    try:   # T0c: a zombie (exited child not yet reaped by its parent) is dead
        if open('/proc/%d/stat' % pid).read().rsplit(')', 1)[1].split()[0] == 'Z':
            return False
    except (OSError, IndexError):
        pass
    try:
        os.kill(pid, 0); return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def release(name, why):
    """move the claim folder aside (atomic rename), so the unit can be claimed again."""
    c = Path(T0) / 'claims' / name; r = Path(T0) / 'claims_released'; r.mkdir(exist_ok=True)
    try:
        os.replace(c, r / ('%s.%s.%d' % (name, why, int(time.time() * 1000))))
    except OSError:
        pass


def claim(name):
    c = Path(T0) / 'claims' / name
    try:
        c.mkdir(parents=True)
    except FileExistsError:
        try:
            o = json.load(open(c / 'owner.json'))
        except Exception:
            return False                                   # being written by its owner right now
        if o['host'] == socket.gethostname() and not alive(int(o['pid'])):
            release(name, 'stale')
            try:
                c.mkdir(parents=True)
            except FileExistsError:
                return False
        else:
            return False
    tmp = c / ('owner.%d.tmp' % os.getpid())
    json.dump(dict(host=socket.gethostname(), pid=os.getpid(), t=time.time()), open(tmp, 'w'))
    os.replace(tmp, c / 'owner.json')
    return True


def all_units():
    """order: +0/+2 of jobs.json, +0/+2 of jobs_a0.json, then +8 of both (demo recordings first within each part)."""
    pl = [json.load(open(Path(T0, f)))['units'] for f in PLANS if Path(T0, f).exists()]
    return [u for x in pl for u in x if u['point'] != 8] + [u for x in pl for u in x if u['point'] == 8]


def cmd_plan_a0():
    p = Path(T0 + '/jobs_a0.json')
    if p.exists():
        sys.exit('jobs_a0.json exists; not overwritten')
    u = json.load(open(T0 + '/jobs.json'))['units']
    json.dump(dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), what='second pass: rows SYS_A0, SYSC_A0 (belief3) where missing',
                   units=[dict(x, name=x['name'] + '__a0') for x in u]), open(p, 'w'), indent=0)
    print(len(u), 'units')


def worker(wid, end):
    units = all_units()
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    est = 200
    for u in units:
        if (Path(T0) / 'done' / (u['name'] + '.json')).exists() or (Path(T0) / 'failed' / (u['name'] + '.txt')).exists():
            continue
        if end and time.time() + est > end:
            log('w%d: end time near, stops' % wid); return
        if not claim(u['name']):
            continue
        log('w%d pid %d starts %s' % (wid, os.getpid(), u['name']))
        lf = Path(T0) / 'logs' / (u['name'] + '.log'); lf.parent.mkdir(exist_ok=True)
        try:
            r = subprocess.run([PY, CODE + '/t0_batch.py', 'unit', u['scene'], str(u['point']), u['name']], env=env, stdout=open(lf, 'a'),
                               stderr=subprocess.STDOUT, timeout=(max(end - time.time(), 1) if end else None))
            ok = r.returncode == 0
        except subprocess.TimeoutExpired:
            log('w%d: hard end time reached inside %s (pictures written so far are kept; claim released)' % (wid, u['name']))
            release(u['name'], 'endtime')
            return
        if ok:
            d = json.load(open(Path(T0) / 'done' / (u['name'] + '.json')))
            log('w%d done %s %.0f s (init %.0f, %d pictures)' % (wid, u['name'], d['total_s'], d['init_s'], d['drawn']))
            est = max(120, d['total_s'])
        else:
            Path(T0 + '/failed').mkdir(exist_ok=True)
            (Path(T0) / 'failed' / (u['name'] + '.txt')).write_text('exit %d; see logs/%s.log\n' % (r.returncode, u['name']))
            log('w%d FAILED %s exit %d' % (wid, u['name'], r.returncode))
            release(u['name'], 'failed')
    log('w%d: no unit left' % wid)


def ordered_units(plans, first):
    """T0c option: units of the given plans only; units whose scene short name is in `first` (at +0/+2) come first, the rest keep
    plan order (+0/+2 before +8, as all_units)."""
    pl = [u for f in plans for u in json.load(open(Path(T0, f)))['units']]
    pl = [u for u in pl if u['point'] != 8] + [u for u in pl if u['point'] == 8]
    head = [u for u in pl if u['point'] != 8 and u['scene'].split('/')[-1] in first]
    return head + [u for u in pl if u not in head]


def base_busy(u):
    """an a0 unit whose jobs.json unit is not done (and not failed) yet: that unit draws all rows itself, so the a0 unit waits
    (with --plans jobs_a0.json,jobs.json the same worker can take the jobs.json unit instead; no picture is drawn twice)."""
    if not u['name'].endswith('__a0'):
        return False
    b = u['name'][:-4]
    return not (Path(T0) / 'done' / (b + '.json')).exists() and not (Path(T0) / 'failed' / (b + '.txt')).exists()


def worker_ordered(wid, end, units, defer):
    """like worker(), but over a fixed ordered list; with defer, an a0 unit whose base unit is not done yet is skipped for now and
    the list is scanned again (every 60 s when only such units are left). Same atomic claims, done and failed markers."""
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    est = 200
    while True:
        left = [u for u in units if not (Path(T0) / 'done' / (u['name'] + '.json')).exists()
                and not (Path(T0) / 'failed' / (u['name'] + '.txt')).exists()]
        if not left:
            break
        if end and time.time() + est > end:
            log('w%d: end time near, stops' % wid); return
        u = None
        for x in left:
            if defer and base_busy(x):
                continue
            if claim(x['name']):
                u = x; break
        if u is None:
            time.sleep(60); continue
        log('w%d pid %d starts %s' % (wid, os.getpid(), u['name']))
        lf = Path(T0) / 'logs' / (u['name'] + '.log'); lf.parent.mkdir(exist_ok=True)
        try:
            r = subprocess.run([PY, CODE + '/t0_batch.py', 'unit', u['scene'], str(u['point']), u['name']], env=env, stdout=open(lf, 'a'),
                               stderr=subprocess.STDOUT, timeout=(max(end - time.time(), 1) if end else None))
            ok = r.returncode == 0
        except subprocess.TimeoutExpired:
            log('w%d: hard end time reached inside %s (pictures written so far are kept; claim released)' % (wid, u['name']))
            release(u['name'], 'endtime')
            return
        if ok:
            d = json.load(open(Path(T0) / 'done' / (u['name'] + '.json')))
            log('w%d done %s %.0f s (init %.0f, %d pictures)' % (wid, u['name'], d['total_s'], d['init_s'], d['drawn']))
            est = max(120, d['total_s']) if d['drawn'] else est
        else:
            Path(T0 + '/failed').mkdir(exist_ok=True)
            (Path(T0) / 'failed' / (u['name'] + '.txt')).write_text('exit %d; see logs/%s.log\n' % (r.returncode, u['name']))
            log('w%d FAILED %s exit %d' % (wid, u['name'], r.returncode))
            release(u['name'], 'failed')
    log('w%d: no unit left' % wid)


def cmd_work_ordered(nproc, end, plans, first, defer):
    units = ordered_units(plans, first)
    log('work (ordered) start nproc %d end %s host %s pid %d plans %s first %s defer %s' % (
        nproc, time.strftime('%H:%M:%S', time.localtime(end)) if end else 'none', socket.gethostname(), os.getpid(), ','.join(plans),
        ','.join(sorted(first)), defer))
    ps = []
    for w in range(nproc):
        pid = os.fork()
        if pid == 0:
            try:
                worker_ordered(w, end, units, defer)
            finally:
                os._exit(0)
        ps.append(pid)
    for pid in ps:
        os.waitpid(pid, 0)
    nd = sum((Path(T0) / 'done' / (u['name'] + '.json')).exists() for u in units)
    log('work (ordered) end: %d of %d units of %s done' % (nd, len(units), ','.join(plans)))


def cmd_work(nproc, end):
    log('work start nproc %d end %s host %s pid %d' % (nproc, time.strftime('%H:%M:%S', time.localtime(end)) if end else 'none',
                                                        socket.gethostname(), os.getpid()))
    ps = []
    for w in range(nproc):
        pid = os.fork()
        if pid == 0:
            try:
                worker(w, end)
            finally:
                os._exit(0)
        ps.append(pid)
    for pid in ps:
        os.waitpid(pid, 0)
    units = all_units()
    nd = sum((Path(T0) / 'done' / (u['name'] + '.json')).exists() for u in units)
    log('work end: %d of %d units done' % (nd, len(units)))
    if nd == len(units):
        Path(T0 + '/FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + ' all %d units\n' % nd)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'plan':
        cmd_plan()
    elif a[0] == 'plan_a0':
        cmd_plan_a0()
    elif a[0] == 'unit':
        cmd_unit(a[1], a[2], a[3] if len(a) > 3 else None)
    elif a[0] == 'work':
        n = int(a[a.index('--nproc') + 1]); e = float(a[a.index('--end') + 1]) if '--end' in a else 0.0
        if '--plans' in a or '--first' in a:     # T0c: ordered work (new option; plain `work` is unchanged)
            pls = a[a.index('--plans') + 1].split(',') if '--plans' in a else list(PLANS)
            fst = set(a[a.index('--first') + 1].split(',')) if '--first' in a else set()
            cmd_work_ordered(n, e, pls, fst, '--defer-busy' in a)
        else:
            cmd_work(n, e)
