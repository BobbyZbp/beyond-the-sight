"""T0M (cards/T0M_builder_sysm_pictures.md; decision C48): scene-memory RETURN pictures (end state at t_return, camera A of
T3/readout_real.json) of the method's SYS-M futures (sys/belief3/SYSM/p{k}/<item>_K4.npz; future 1 = SYS sample 0) for all 126 dev
recordings at +0 and +2. CPU only (CUDA_VISIBLE_DEVICES empty; the renderer needs no GPU).

Per unit (recording, point): the futures that need a picture are replayed EXACTLY as code/dk1_replay.py does (sys_replay.replay_item,
teacher A0, seed 0; FAILED unless the replayed end state is within 1 mm / 1 deg of the stored member; the replayed end state is drawn),
then the memory is written ONCE from frames up to the point's look end only (leak guard: asserted and logged per unit) and the end
pictures are drawn with the same renderer, export and camera as code/t0_batch.py:
    sys/t0/SYSM/p{k}/s{i}/<scene__>/<camera>/<t_return>.png (+ _seen.png), i = 1, 2, 3 for futures 2-4;
    s0 (future 1) = SYS_A0 sample 0: only a LINK.json pointing at sys/t0/SYS_A0/p{k}/s0/... (drawn here only if that picture is missing).
End picture only (no trajectory pictures). Futures that do not exist (moved vector equal to an earlier future's: the "fill" recordings
of tables/sys_futures.csv) are written as "absent" (no picture), listed in sys/t0/SYSM/ABSENT.json.

    python t0m_batch.py plan                          -> sys/t0/SYSM/jobs.json, ABSENT.json, queue/<unit> (one empty file per unit)
    python t0m_batch.py unit <scene> <point>          -> one unit (called by work in a child process)
    python t0m_batch.py work --nproc N [--end EPOCH]  -> N worker processes (fork); each unit in its own child process
    python t0m_batch.py status                        -> counts of queue / claims / done / failed
    python t0m_batch.py release <host>                -> put claims of <host> back in the queue (a dead node; by hand)
Claims: os.rename(queue/<unit>, claims/<unit>@<host>@<pid>) (atomic: exactly one process wins, also across nodes on one file
system). Done: done/<unit>.json (then the claim is removed). Failed: failed/<unit>.txt with the error text (not retried). A claim
whose owner is dead on THIS host, or older than 1 h (a unit takes about 3 min), goes back to the queue. At the end time a running
unit is killed and its claim goes back to the queue (pictures already written are complete: .tmp + rename, and are skipped later).
Progress: sys/t0/SYSM/progress.log.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
T0 = OO + '/sys/t0'
SM = T0 + '/SYSM'
CODE = OO + '/code'
PY = B + '/env/rfr/bin/python'
POINTS = (0, 2)
LOOK = {0: 3, 2: 5, 8: 11}
STALE_S = 3600
sys.path.insert(0, CODE)


def dev_list():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def uname(sc, p):
    return 'sysm__%s__p%d' % (sc.replace('/', '__'), p)


def log(msg):
    with open(SM + '/progress.log', 'a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')


def out_path(row, p, s, sc, cam, tr):
    """same layout as t0_batch.out_path"""
    return Path(T0) / row / ('p%d' % p) / ('s%d' % s) / sc.replace('/', '__') / str(cam) / ('%05d.png' % tr)


def sysm_npz(p, item):
    return OO + '/sys/belief3/SYSM/p%d/%s_K4.npz' % (p, item)


def absent_futures(zm):
    """futures (0-based 1..3) whose moved vector equals an earlier future's (PR8 fill cycling): not a distinct future."""
    M = np.asarray(zm['moved'])
    return [j for j in range(1, 4) if any((M[j] == M[i]).all() for i in range(j))]


# ---------------------------------------------------------------- plan
def cmd_plan():
    import egb as E
    Path(SM).mkdir(parents=True, exist_ok=True)
    if Path(SM, 'jobs.json').exists():
        print('jobs.json exists; not overwritten'); return
    dev = dev_list()
    order = [i for i in range(0, 120, 15)] + [i for i in range(0, 120, 5) if i % 15]
    order += [i for i in range(len(dev)) if i not in order]
    assert sorted(order) == list(range(len(dev))) and len(dev) == 126
    units, absent = [], {}
    its = {p: E.items_for(p) for p in POINTS}
    for i in order:
        for p in POINTS:
            sc = dev[i]; it = its[p][sc]
            zm = np.load(sysm_npz(p, it['item']))
            ab = absent_futures(zm)
            assert bool(zm['fill']) == bool(ab), (sc, p, bool(zm['fill']), ab)
            if ab:
                absent.setdefault('p%d' % p, {})[sc] = [j + 1 for j in ab]
            units.append(dict(scene=sc, point=p, dev_index=i, name=uname(sc, p), item=it['item'], absent_futures=[j + 1 for j in ab]))
    json.dump(dict(written=time.strftime('%F %T'), card='cards/T0M_builder_sysm_pictures.md',
                   rule='absent = future (1-based) whose moved vector equals an earlier future (npz fill=True); no picture is drawn',
                   n_recordings={k: len(v) for k, v in absent.items()}, absent=absent), open(SM + '/ABSENT.json', 'w'), indent=1)
    json.dump(dict(written=time.strftime('%F %T'), order='C48 demo indices 0,15,..,105, then C21 indices 0,5,..,115, then the rest; +0 and +2',
                   units=units), open(SM + '/jobs.json', 'w'), indent=0)
    q = Path(SM, 'queue'); q.mkdir(exist_ok=True)
    for d in ('claims', 'done', 'failed', 'logs'):
        Path(SM, d).mkdir(exist_ok=True)
    for u in units:
        if not Path(SM, 'done', u['name'] + '.json').exists():
            Path(q, u['name']).touch()
    print(len(units), 'units;', {k: len(v) for k, v in absent.items()}, 'recordings with absent futures')


# ---------------------------------------------------------------- unit
def ensure_export(sc, p, it, look, cam, tr):
    """the minimal export of t0_batch.cmd_unit; existing exports (written by t0_batch) are checked, not rewritten."""
    short = sc.split('/')[-1]
    ed = Path(T0) / '_export' / ('p%d' % p) / short
    tt = look[-1]
    if (ed / 'look' / 'true.json').exists() and (ed / 'scene.json').exists():
        tj = json.load(open(ed / 'look' / 'turn.json'))
        assert tj['t_turn'] == tt and tj['t_return'] == tr and list(tj['look']) == look, (ed, tj)
        assert json.load(open(ed / 'scene.json'))['camera_A'] == cam
        return ed, 'reused'
    z = np.load('%s/data/gs_physics/converted/%s.npz' % (B, sc)); frames = [int(f) for f in z['frames']]; oids = [int(o) for o in z['object_ids']]
    P, Q, V = z['position'], z['quaternion'], z['valid']
    i0, i1 = frames.index(tt), frames.index(tr)
    (ed / 'look').mkdir(parents=True, exist_ok=True)
    pose = lambda i: [[*map(float, P[i, k]), *map(float, Q[i, k])] if bool(V[i, k]) else None for k in range(len(oids))]
    json.dump(dict(scene=sc, camera_A=cam, note='T0 minimal export (code/t0_batch.py); turn = look end of point +%d' % p),
              open(ed / 'scene.json', 'w'), indent=1)
    json.dump(dict(t_turn=tt, t_return=tr, look=look, point=p), open(ed / 'look' / 'turn.json', 'w'), indent=1)
    json.dump(dict(frames=[tt, tr], object_ids=oids, pose=[pose(i0), pose(i1)], what='converted labels'), open(ed / 'look' / 'true.json', 'w'))
    return ed, 'written'


def cmd_unit(sc, p):
    p = int(p); t_start = time.time()
    import egb as E
    it = E.items_for(p)[sc]
    g = np.load(it['seen']); look = [int(f) for f in g['frames']]
    assert len(look) == LOOK[p], (sc, p, look)
    tt = look[-1]
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames'][sc]
    cam, tr = rr['camera'], int(rr['t_return'])
    oids = [int(o) for o in g['object_ids']]
    zm = np.load(sysm_npz(p, it['item'])); zs = np.load(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (p, it['item']))
    assert int(zm['member_index'][0]) == int(zs['member_index'][0]), 'SYS-M future 1 != SYS sample 0'
    members = np.asarray(zm['member_index'], int)
    stored = np.load(it['A0'])
    assert np.allclose(zm['position'], stored['position'][members], equal_nan=True)
    assert zm['position'].shape[:2] == (4, len(oids)), zm['position'].shape
    ab = absent_futures(zm)
    rec = dict(scene=sc, point=p, look=look, t_turn_memory=tt, t_return=tr, camera=cam, unit=uname(sc, p), item=it['item'],
               row='SYSM', sampler='SYS-M (C29/C48; sys/belief3/SYSM)', member_index=members.tolist(),
               absent_futures=[j + 1 for j in ab], mass_norm=[float(x) for x in zm['mass_norm']])
    # future 1: link to SYS_A0 s0 when that picture exists
    s0 = out_path('SYS_A0', p, 0, sc, cam, tr)
    f1_draw = not s0.exists()
    ln = out_path('SYSM', p, 0, sc, cam, tr).parent / 'LINK.json'
    if not f1_draw and not ln.exists():
        ln.parent.mkdir(parents=True, exist_ok=True)
        tmp = ln.with_name('LINK.json.tmp')
        json.dump(dict(future=1, same_as=str(s0), seen=str(s0.with_name(s0.stem + '_seen.png')), member=int(members[0]),
                       why='SYS-M future 1 = SYS sample 0 (same member, asserted); picture drawn by code/t0_batch.py row SYS_A0'), open(tmp, 'w'), indent=1)
        os.replace(tmp, ln)
    # futures to draw: (future index 0-based, folder s)
    want = ([0] if f1_draw else []) + [j for j in (1, 2, 3) if j not in ab]
    todo = [j for j in want if not out_path('SYSM', p, j, sc, cam, tr).exists()]
    rec['future1'] = 'drawn here (SYS_A0 s0 missing)' if f1_draw else 'link to %s' % s0
    t_rep = 0.0; t_init = 0.0; times = []; leak = None; chk = None
    if todo:
        import sys_replay as R
        R.set_teacher('A0', p)
        R.run_args(it, 'A0', p)
        t0 = time.time()
        sel = members[todo]
        r = R.replay_item(it, 'A0', p, sel, None)
        t_rep = time.time() - t0
        chk = dict(max_end_pos_diff_m=r['dpos'], max_end_angle_diff_deg=r['dang'], max_assim_weight_diff=r['wdiff'],
                   max_end_pos_diff_vs_SYSM_npz_m=float(np.nanmax(np.abs(r['Pout'][:, -1] - zm['position'][todo]))),
                   replay_last_frame=int(r['frames'][-1]))
        if not (r['dpos'] < 1e-3 and r['dang'] < 1.0):
            raise RuntimeError('replay FAILED: end state differs from stored member: %s' % chk)
        assert (np.isfinite(r['Pout'][:, -1]) == np.isfinite(zm['position'][todo])).all(), 'replayed / stored NaN pattern differs'
        assert int(r['frames'][-1]) == tr, ('replay does not end at t_return', int(r['frames'][-1]), tr)
        ed, exp = ensure_export(sc, p, it, look, cam, tr)
        rec['export'] = '%s (%s)' % (ed, exp)
        stub = Path(T0) / '_assets_stub' / ('scene_' + sc.split('/')[-1][-5:]) / '1'; stub.mkdir(parents=True, exist_ok=True)
        if not (stub / 'asset.json').exists():
            json.dump(dict(object_id=1, kind='pin', note='T0 stub: type override only; no texture'), open(stub / 'asset.json', 'w'))
        import g2_render_gt as G2R
        G2R.set_env(sc)
        os.environ['RFR_SM_ASSETS'] = str(stub.parent)
        from rfr.gen3c_bridge import r_film
        from PIL import Image
        t0 = time.time(); F = r_film.Film(str(ed), 'look'); t_init = time.time() - t0
        # leak guard: the memory is written from frames <= the look end of this point only
        mf = sorted({int(f) for (_, f) in F.M.views})
        leak = dict(look_end=tt, memory_t_turn=int(F.M.t_turn), film_t_turn=int(F.tt), memory_max_frame=max(mf), memory_n_frames=len(mf),
                    t_return=tr)
        assert F.M.t_turn == tt and F.tt == tt and max(mf) <= tt and max(int(f) for f in F.M.frames) <= tt < tr, ('LEAK', leak)
        leak['ok'] = True
        for n, j in enumerate(todo):
            o = out_path('SYSM', p, j, sc, cam, tr); o.parent.mkdir(parents=True, exist_ok=True)
            poses = {oids[k]: [*map(float, r['Pout'][n, -1, k]), *map(float, r['Qout'][n, -1, k])] for k in range(len(oids))}
            t1 = time.time(); img, seen, obj = F.draw(poses, cam); times.append(round(time.time() - t1, 2))
            tmp = o.with_name(o.stem + '.tmp.png'); Image.fromarray(img).save(tmp)
            Image.fromarray((seen * 255).astype(np.uint8)).save(o.with_name(o.stem + '_seen.png'))
            os.replace(tmp, o)
            json.dump(dict(future=j + 1, member=int(members[j]), mass_norm=float(zm['mass_norm'][j]),
                           moved_objects=[int(x) for x, m in zip(zm['objects'], zm['moved'][j]) if m]),
                      open(o.with_name(o.stem + '_meta.json'), 'w'), indent=1)
    rec.update(drawn=len(todo), drawn_futures=[j + 1 for j in todo], replay_s=round(t_rep, 1), replay_check=chk, init_s=round(t_init, 2),
               draw_s=times, leak_guard=leak, total_s=round(time.time() - t_start, 1),
               objects_without_label_at_look_end=[oids[k] for k in range(len(oids)) if not bool(g['valid'][-1, k])],
               pictures={'f%d' % (j + 1): ('absent' if j in ab else str(ln) if (j == 0 and not f1_draw) else str(out_path('SYSM', p, j, sc, cam, tr)))
                         for j in range(4)},
               host=socket.gethostname(), finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    if leak:
        log('leak guard %s: memory frames <= %d (look end), t_return %d: OK' % (uname(sc, p), leak['memory_max_frame'], tr))
    Path(SM, 'done').mkdir(exist_ok=True)
    tmp = Path(SM, 'done', rec['unit'] + '.json.tmp'); json.dump(rec, open(tmp, 'w'), indent=1, default=float)
    os.replace(tmp, Path(SM, 'done', rec['unit'] + '.json'))


# ---------------------------------------------------------------- claims and workers
def alive(pid):
    try:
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


def unclaim(cname, why):
    name = cname.split('@')[0]
    try:
        os.rename(Path(SM, 'claims', cname), Path(SM, 'queue', name))
        log('claim %s back to queue (%s)' % (cname, why))
    except OSError:
        pass


def release_stale():
    me = socket.gethostname()
    for c in os.listdir(Path(SM, 'claims')):
        try:
            name, host, pid, t = c.split('@')
            age = time.time() - float(t)
        except ValueError:
            continue
        if (host == me and not alive(int(pid))) or age > STALE_S:
            unclaim(c, 'stale (host %s pid %s, age %.0f s)' % (host, pid, age))


def try_claim(name):
    """claim name = <unit>@<host>@<pid>@<epoch>: the claim's age is read from its name (rename keeps the queue file's mtime)."""
    cname = '%s@%s@%d@%d' % (name, socket.gethostname(), os.getpid(), int(time.time()))
    try:
        os.rename(Path(SM, 'queue', name), Path(SM, 'claims', cname))
    except FileNotFoundError:
        return None
    return cname


def drop_claim(cname):
    try:
        os.remove(Path(SM, 'claims', cname))
    except OSError:
        pass


CUR = {'cname': None, 'child': None}


def on_term(signum, frame):
    ch = CUR['child']
    if ch is not None and ch.poll() is None:
        ch.kill()
    if CUR['cname']:
        unclaim(CUR['cname'], 'signal %d' % signum)
    os._exit(0)


def worker(wid, end, units):
    signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    while True:
        if end and time.time() + 60 > end:
            log('w%d: end time near, stops' % wid); return
        release_stale()
        u = None
        q = set(os.listdir(Path(SM, 'queue')))
        for x in units:
            if x['name'] in q:
                c = try_claim(x['name'])
                if c and Path(SM, 'done', x['name'] + '.json').exists():     # done by a direct `unit` call: drop from the queue
                    drop_claim(c); continue
                if c:
                    u = x; CUR['cname'] = c; break
        if u is None:
            log('w%d: no unit left in the queue' % wid); return
        log('w%d pid %d host %s starts %s' % (wid, os.getpid(), socket.gethostname(), u['name']))
        lf = Path(SM, 'logs', u['name'] + '.log')
        ch = subprocess.Popen([PY, CODE + '/t0m_batch.py', 'unit', u['scene'], str(u['point'])], env=env, stdout=open(lf, 'a'),
                              stderr=subprocess.STDOUT)
        CUR['child'] = ch
        try:
            rc = ch.wait(timeout=(max(end - time.time(), 1) if end else None))
        except subprocess.TimeoutExpired:
            ch.kill(); ch.wait()
            log('w%d: end time reached inside %s (pictures written so far are kept)' % (wid, u['name']))
            unclaim(CUR['cname'], 'end time'); CUR['cname'] = None
            return
        CUR['child'] = None
        if rc == 0 and Path(SM, 'done', u['name'] + '.json').exists():
            d = json.load(open(Path(SM, 'done', u['name'] + '.json')))
            log('w%d done %s %.0f s (replay %.0f, init %.0f, %d pictures)' % (wid, u['name'], d['total_s'], d['replay_s'], d['init_s'], d['drawn']))
            drop_claim(CUR['cname'])
        else:
            tail = open(lf).read()[-3000:]
            Path(SM, 'failed', u['name'] + '.txt').write_text('exit %d on %s; log %s\n---\n%s\n' % (rc, socket.gethostname(), lf, tail))
            log('w%d FAILED %s exit %d' % (wid, u['name'], rc))
            drop_claim(CUR['cname'])
        CUR['cname'] = None


def cmd_work(nproc, end):
    units = json.load(open(SM + '/jobs.json'))['units']
    log('work start nproc %d end %s host %s pid %d' % (nproc, time.strftime('%H:%M:%S', time.localtime(end)) if end else 'none',
                                                        socket.gethostname(), os.getpid()))
    ps = []
    for w in range(nproc):
        pid = os.fork()
        if pid == 0:
            try:
                worker(w, end, units)
            except Exception:
                log('w%d crashed: %s' % (w, traceback.format_exc()[-500:]))
            finally:
                os._exit(0)
        ps.append(pid)

    def fwd(signum, frame):
        for pid in ps:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    signal.signal(signal.SIGTERM, fwd)
    for pid in ps:
        while True:
            try:
                os.waitpid(pid, 0); break
            except ChildProcessError:
                break
            except InterruptedError:
                continue
    nd = sum(Path(SM, 'done', u['name'] + '.json').exists() for u in units)
    log('work end: %d of %d units done' % (nd, len(units)))
    if nd == len(units):
        Path(SM, 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + ' all %d units\n' % nd)


def cmd_status():
    units = json.load(open(SM + '/jobs.json'))['units']
    cnt = {d: len(os.listdir(Path(SM, d))) for d in ('queue', 'claims', 'done', 'failed')}
    print(len(units), 'units;', cnt)


def cmd_release(host):
    for c in os.listdir(Path(SM, 'claims')):
        if c.split('@')[1:2] == [host]:
            unclaim(c, 'released by hand (host %s)' % host)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'plan':
        cmd_plan()
    elif a[0] == 'unit':
        sc = a[1] if '/' in a[1] else 'bowling/train/' + a[1]
        cmd_unit(sc, a[2])
    elif a[0] == 'work':
        n = int(a[a.index('--nproc') + 1]); e = float(a[a.index('--end') + 1]) if '--end' in a else 0.0
        cmd_work(n, e)
    elif a[0] == 'status':
        cmd_status()
    elif a[0] == 'release':
        cmd_release(a[1])
