"""Card BL1 (builder, 2026-12-12): shared harness for the base3 video baseline rows (decision.md C20). CPU-tested on the login node;
nothing here submits a job. One model module per row (code/base3_<model>.py) supplies the model; this file supplies the queue,
the speed rule, the worker loop, the stand-ins for the dry tests and the requeue.

Protocol (decision.md C20, copied): same look frames as base VACE (as many as the model accepts; logged); ONE fixed neutral prompt =
the base VACE row's prompt (e3_vace_continue.PROMPT); default sampler settings of the model's released example; seeds 0 and 1; points
+0 and +2; the 126 dev recordings; read-out v2 at the return frame. Speed rule: the first clip is timed on the GPU; above 5 min per
clip every second recording of the sorted list (indices 0, 2, 4, ...), above 15 min every fourth (0, 4, 8, ...).

Queue layout: jobs/run_base3/<ROW>/queue/{tier4,tier2,tier1}/{todo,claimed/<tag>,done}; tier4 = sorted dev indices 0, 4, 8, ...;
tier2 = 2, 6, 10, ...; tier1 = the odd indices. Unit files are named <dev index 3 digits>_p<k>_s<seed>_<scene>.json, so a tier is
worked recording by recording (both points and seeds of a recording before the next one).
"The first clip" (fixed here, before any clip): the first unit file of tier4 in name order (written by base3_units.py to
<ROW>/first_unit.json). Its clip_seconds (generation only, model load excluded, from its meta.json, whoever made it: smoke or main
job) decides, once, ROOT/speed.json = {"first_clip_seconds", "allowed": tiers}: <= 300 s all tiers; 300-900 s tier4 + tier2;
> 900 s tier4 only. speed.json is created exclusively (os.link), never overwritten. Until it exists workers take tier4 units only.
"""
import gc
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RUN3 = OO + '/jobs/run_base3'
sys.path.insert(0, OO + '/code')
import e3_curve as EC  # noqa: E402  (frozen pipeline of the base row: clip_spec, real_frames, E = e3_vace_continue)

E = EC.E
PROMPT = E.PROMPT                    # the base VACE row's prompt (C20: ONE fixed neutral prompt)
FPS_REAL = EC.FPS_REAL               # 15.0
TIERS = ('tier4', 'tier2', 'tier1')
SPEED_ALL, SPEED_HALF = 300.0, 900.0


class ClipTimeout(Exception):
    pass


def dev_list():
    d = sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])
    assert len(d) == 126, len(d)
    return d


def tier_of(i):
    return 'tier4' if i % 4 == 0 else ('tier2' if i % 2 == 0 else 'tier1')


def allowed_tiers(sec):
    return ['tier4'] + (['tier2'] if sec <= SPEED_HALF else []) + (['tier1'] if sec <= SPEED_ALL else [])


def unit_name(i, point, seed, scene):
    return '%03d_p%d_s%d_%s.json' % (i, point, seed, scene.split('/')[-1])


def clip_dir(out, spec):
    return Path(out) / ('p%d' % spec['point']) / spec['scene'].replace('/', '__') / ('seed%d' % spec['seed'])


def rgb_path(scene, cam, t):
    return E.RAW / scene.split('/')[0] / scene.split('/')[-1] / cam / 'rgb' / ('%05d.jpg' % t)


def last_rgb(scene, cam):
    d = E.RAW / scene.split('/')[0] / scene.split('/')[-1] / cam / 'rgb'
    return max(int(f[:5]) for f in os.listdir(d) if f.endswith('.jpg'))


def real_at(spec, cam, n, i0, fps):
    """camera A real frames on a model time base: model frame i <-> real frame look_end + round((i - i0) * 15 / fps), clamped to the
    recording. Returns (list of uint8 HxWx3 640x480 frames, list of real indices)."""
    hi = last_rgb(spec['scene'], cam)
    ts = [min(max(int(round(spec['look_end'] + (i - i0) * FPS_REAL / fps)), 0), hi) for i in range(n)]
    cache = {}
    for t in set(ts):
        cache[t] = np.array(Image.open(rgb_path(spec['scene'], cam, t)))[..., :3]
    return [cache[t] for t in ts], ts


class StandIn:
    """--dry stand-in for a model pipeline (CPU, no weights). Called with the model's real call arguments; returns `.frames[0]` =
    float array (N, H, W, 3) in [0, 1] made by the model module's standin_frames(spec, kw) (camera A's REAL frames on the model's
    time base through the module's own layout code), after `steps` calls of callback_on_step_end (diffusers signature).
    forever=True: the step loop never ends (each step sleeps step_s), so only the callback's ClipTimeout ends it."""
    def __init__(self, make, steps=3, forever=False, step_s=0.2):
        self.make, self.steps, self.forever, self.step_s, self.spec, self.calls = make, steps, forever, step_s, None, []

    def __call__(self, **kw):
        self.calls.append(sorted(kw))
        cb, i = kw.get('callback_on_step_end'), 0
        while self.forever or i < self.steps:
            time.sleep(self.step_s)
            if cb is not None:
                cb(self, i, 1000 - i, {})
            i += 1

        class R:
            pass
        r = R(); r.frames = [self.make(self.spec, kw)]
        return r


def check_call(fn, kw):
    """bind the call arguments to the real pipeline __call__ signature (dry check without weights); returns the unknown names"""
    import inspect
    sig = inspect.signature(fn)
    return sorted(k for k in kw if k not in sig.parameters)


def write_json_x(path, obj):
    """create `path` exclusively (never overwrite); returns True if this call created it"""
    path = Path(path); tmp = path.parent / ('.%s.%s.%d.tmp' % (path.name, socket.gethostname(), os.getpid()))   # T11: own tmp per host + pid
    tmp.write_text(json.dumps(obj, indent=1))
    try:
        os.link(tmp, path); return True
    except FileExistsError:
        return False
    finally:
        os.unlink(tmp)


def speed_state(root, out):
    """-> speed dict, creating ROOT/speed.json from the first unit's FINISHED clip if that clip exists and the file does not"""
    sp = Path(root) / 'speed.json'
    if sp.exists():
        return json.loads(sp.read_text())
    fu = Path(root) / 'first_unit.json'
    if not fu.exists():
        return None
    first = json.loads(fu.read_text())
    od = clip_dir(out, first['spec'])
    if (od / 'FINISHED').exists():
        sec = float(json.loads((od / 'meta.json').read_text())['clip_seconds'])
        st = dict(first_unit=first['unit'], first_clip_seconds=sec, allowed=allowed_tiers(sec), clip=str(od),
                  rule='decision.md C20: <= 300 s all tiers; <= 900 s every second recording (tier4 + tier2); else every fourth (tier4)',
                  dry=json.loads((od / 'base3.json').read_text()).get('dry') if (od / 'base3.json').exists() else None,
                  written=time.strftime('%Y-%m-%d %H:%M:%S'), host=socket.gethostname())
        write_json_x(sp, st)
        return json.loads(sp.read_text())
    return None


def claim(root, qname, tag, fits=None):
    """first unit in file-name order (that fits), taken by atomic rename (as e3_curve.claim)"""
    todo = Path(root) / 'queue' / qname / 'todo'
    cl = Path(root) / 'queue' / qname / 'claimed' / tag; cl.mkdir(parents=True, exist_ok=True)
    for f in sorted(os.listdir(todo)) if todo.exists() else []:
        if not f.endswith('.json'):
            continue
        if fits is not None:
            try:
                if not fits(json.loads((todo / f).read_text())):
                    continue
            except (FileNotFoundError, ValueError):
                continue
        try:
            os.rename(todo / f, cl / f)
            return cl / f
        except (FileNotFoundError, OSError):
            continue
    return None


def n_todo(root, tiers=TIERS):
    return sum(len([f for f in os.listdir(Path(root) / 'queue' / q / 'todo') if f.endswith('.json')])
               for q in tiers if (Path(root) / 'queue' / q / 'todo').exists())


def node_lock(job):
    """one model load at a time per node (CPU RAM), as e3_curve.node_lock"""
    lk = '/tmp/oov2_base3_load_%s' % job; t0 = time.time()
    while True:
        try:
            os.mkdir(lk); return lk
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lk) > 1800:
                    os.rmdir(lk); continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > 3600:
                return None
            time.sleep(5)


def worker(M, a):
    """claim -> generate -> done, until the allowed tiers are empty, STOP exists, or no unit fits before --hard-end.
    a: root, out, tag, hard_end (epoch, 0 = none), limit_s (per-clip absolute limit), dry ('' | standin | forever | tiny), wait_s."""
    import torch
    root, out = Path(a.root), Path(a.out)
    log = root / 'logs' / ('worker_%s.jsonl' % a.tag); log.parent.mkdir(parents=True, exist_ok=True)

    def wlog(**kw):
        kw.setdefault('time', time.strftime('%Y-%m-%d %H:%M:%S'))
        with open(log, 'a') as f:
            f.write(json.dumps(kw) + '\n')
    lk = node_lock(a.tag.split('_')[0]) if not a.dry else None
    t0 = time.time()
    try:
        pipe, dev = M.load(a.dry)
    finally:
        if lk:
            os.rmdir(lk)
    if dev == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    gib = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if dev == 'cuda' else 0.0
    wlog(event='loaded', row=M.ROW, model=M.MODEL_ID, revision=M.REVISION, dry=a.dry, seconds=time.time() - t0,
         host=socket.gethostname(), cuda=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu_gib=round(gib, 1))
    mem = lambda: (torch.cuda.max_memory_allocated() / 2 ** 30) if dev == 'cuda' else 0.0
    secs, n = [], 0

    prior = float(os.environ.get('BASE3_PRIOR_S', M.PRIOR_S))          # env: dry-test hook only

    def est():
        return (np.mean(secs) if secs else prior) * 1.25

    def fits(u):
        return not a.hard_end or time.time() + est() < a.hard_end
    waited = 0.0
    while True:
        if (root / 'STOP').exists():
            wlog(event='stop_file'); break
        sp = speed_state(root, out)
        allowed = sp['allowed'] if sp else ['tier4']
        u = None
        for q in allowed:
            u = claim(root, q, a.tag, fits)
            if u is not None:
                break
        if u is None:
            if sp is None and n_todo(root, ('tier2', 'tier1')) and waited < a.wait_s and fits(None):
                time.sleep(10); waited += 10; continue            # first clip not timed yet (another worker is on it)
            wlog(event='no_unit', allowed=allowed, todo_left=n_todo(root), speed=sp is not None); break
        spec = json.loads(u.read_text())
        od = clip_dir(out, spec); od.mkdir(parents=True, exist_ok=True)
        rec = dict(event='clip', unit=u.name, tier=u.parent.parent.parent.name, tag=a.tag)
        if (od / 'FINISHED').exists():
            rec.update(skipped=True)
        else:
            for f in ('FAILED',):
                if (od / f).exists():
                    os.unlink(od / f)
            lim = a.limit_s
            hard_bound = bool(a.hard_end) and (a.hard_end - time.time()) < lim
            if a.hard_end:
                lim = min(lim, max(a.hard_end - time.time(), 1))
            if hasattr(pipe, 'spec'):
                pipe.spec = spec                                       # stand-in only
            try:
                sec = M.generate(pipe, dev, spec, od, lim, a.dry)
                (od / 'base3.json').write_text(json.dumps(dict(row=M.ROW, unit=u.name, tag=a.tag, dry=a.dry or None, model=M.MODEL_ID,
                                                               revision=M.REVISION, peak_gib=mem(), host=socket.gethostname())))
                secs.append(sec); rec.update(seconds=sec, peak_gib=mem())
            except (ClipTimeout, EC.ClipTimeout) as e:
                if hard_bound:                                         # job end, not a slow clip: unit back to todo
                    os.rename(u, root / 'queue' / rec['tier'] / 'todo' / u.name)
                    wlog(event='requeue_hard_end', unit=u.name, msg=str(e)); break
                (od / 'FAILED').write_text('timeout: %s\n' % e); rec.update(failed=True, timeout=True)
            except torch.cuda.OutOfMemoryError:
                (od / 'FAILED').write_text(traceback.format_exc()); rec.update(failed=True, oom=True, gpu_gib=round(gib, 1))
                gc.collect(); torch.cuda.empty_cache()
            except Exception:
                (od / 'FAILED').write_text(traceback.format_exc()); rec.update(failed=True)
        done = root / 'queue' / rec['tier'] / 'done'; done.mkdir(exist_ok=True)
        os.rename(u, done / u.name)
        wlog(**rec); n += 1
        speed_state(root, out)
        if rec.get('oom'):
            break
    wlog(event='exit', clips=n, mean_seconds=float(np.mean(secs)) if secs else None, peak_gib=mem())


def requeue(root, live=None, failed=False):
    """stale claims of jobs not in `squeue --me` back to todo; failed=True also moves done units whose clip has FAILED back to todo
    (and deletes the FAILED file). Tags start with the job id."""
    root = Path(root)
    if live is None:
        live = subprocess.run(['squeue', '--me', '-h', '-o', '%i'], capture_output=True, text=True).stdout.split()
    n = nf = 0
    for q in TIERS:
        cl = root / 'queue' / q / 'claimed'
        for tagdir in (cl.iterdir() if cl.exists() else []):
            if tagdir.name.split('_')[0] in live:
                continue
            for f in tagdir.iterdir():
                os.rename(f, root / 'queue' / q / 'todo' / f.name); n += 1
    if failed:
        out = Path(json.loads((root / 'row.json').read_text())['out'])
        for q in TIERS:
            dd = root / 'queue' / q / 'done'
            for f in (sorted(dd.iterdir()) if dd.exists() else []):
                od = clip_dir(out, json.loads(f.read_text()))
                if (od / 'FAILED').exists() and not (od / 'FINISHED').exists():
                    os.unlink(od / 'FAILED'); os.rename(f, root / 'queue' / q / 'todo' / f.name); nf += 1
    print('requeued stale claims', n, 'failed units', nf)
    return n, nf


def save_clip(frames, od, fps, ri, to640):
    """frames uint8 (N, H, W, 3): clip.mp4 at the model's fps; readout_frame.png = frame ri mapped back to camera A's 640x480"""
    import imageio
    w_ = imageio.get_writer(str(od / 'clip.mp4'), fps=fps); [w_.append_data(f) for f in frames]; w_.close()
    rf = to640(frames[ri])
    assert rf.shape == (480, 640, 3), rf.shape
    Image.fromarray(rf).save(od / 'readout_frame.png')


def main(M):
    """CLI of a model module: worker | requeue"""
    import argparse
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd')
    w = sp.add_parser('worker'); w.add_argument('--root', default=RUN3 + '/' + M.ROW); w.add_argument('--out', default='')
    w.add_argument('--tag', required=True); w.add_argument('--hard-end', type=float, default=0)
    w.add_argument('--limit-s', type=float, default=M.LIMIT_S); w.add_argument('--wait-s', type=float, default=3600)
    w.add_argument('--dry', default='', choices=['', 'standin', 'forever', 'tiny'])
    r = sp.add_parser('requeue'); r.add_argument('--root', default=RUN3 + '/' + M.ROW); r.add_argument('--failed', action='store_true')
    r.add_argument('--live', default=None, help='comma list of live job ids (test hook; default: squeue --me)')
    a = ap.parse_args()
    if a.cmd == 'worker':
        a.out = a.out or json.loads((Path(a.root) / 'row.json').read_text())['out']
        return worker(M, a)
    if a.cmd == 'requeue':
        return requeue(a.root, a.live.split(',') if a.live is not None else None, a.failed)
    ap.print_help()
