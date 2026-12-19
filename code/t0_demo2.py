"""T0b step 3 (cards/T0b_renderer_a0rows.md): Tier 0 demo videos, version 2, with the belief ANIMATED from trajectory files.
CPU only. Output: demo/tier0_v2/ (demo/tier0 is kept as it is).

    python t0_demo2.py traj  <scene> <point> <samples e.g. 0 or 0,1,2,3>
        draws every trajectory frame of NAIVE sample 0 (sys/naive/p{k}/<item>_K4_traj.npz, only with sample 0) and of SYS_A0 samples
        (sys/belief3/SYS/p{k}/<item>_K4_traj.npz) with the scene-memory renderer; the memory is written ONCE from frames up to the
        point's look end only (same minimal export as code/t0_batch.py) -> demo/tier0_v2/_traj/<ROW>/p{k}/s{s}/<scene>/<frame>.png
        (resumable, atomic). One scene per process (RFR_SM_ASSETS is read at import).
    python t0_demo2.py video <scene> <point>     -> <scene>_p{k}.mp4, <scene>_p{k}_futures.png, <scene>_p{k}.json
    python t0_demo2.py futures <scene> <point>   -> <scene>_p{k}_futures.mp4 (real | SYS_A0 samples 0-3 animated)
Columns of the main video: real | frozen memory | base video model | naive physics | ours (= SYS_A0, decision C13).
  phase 1 look: real look frames in every column.
  phase 2 camera away: real plays the recording ("ground truth, not seen"); frozen memory, naive physics and ours show, in an inset
    on a dark panel, what each believes at that frame (frozen = the last look frame; naive / ours = their trajectory sample 0 drawn
    by the scene-memory renderer); base video model: dark "camera away" panel.
  phase 3 camera returns (held 2 s): full size; naive / ours = the trajectory's end state (= the K4 end pose).
  Ticks / crosses: read-out v2 (code/readout2.py) per scored pin against the FROZEN outcome; same reference frame A as on real frames.
  Timing: 30 fps = real time. Slow motion (each frame shown 4 times), rule v2b (T0c, 2026-12-12; replaces v2a = every frame in which a
    pin moved > 2 mm per frame): ground-truth contact c = the first labelled frame in which any pin's position (converted labels) is more
    than 2 cm from its first labelled position in the recording (pins = the scored pins of readout_real "pins"; the ball is not
    counted: it moves from the start, and its class label is wrong in some recordings, e.g. 00061, 00109, 00139); slowed frames =
    c-5 .. c+15, clipped to the camera-away period (look end + 1 .. t_return - 1); no moved pin -> no slow motion.
    python t0_demo2.py video <scene> <point> --reassemble   -> keeps the old <scene>_p{k}.mp4/.json as *_v2a.mp4/.json and assembles
        again from the cached pictures (nothing is drawn)
    python t0_demo2.py futures_png <scene> <point>   -> <scene>_p{k}_futures.png/.json: real return frame | SYS_A0 samples 0-3, and a
        second row naive physics samples 0-3 (end states at t_return; trajectory end picture, else the sys/t0 picture)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
OUT = OO + '/demo/tier0_v2'
sys.path.insert(0, OO + '/code')
import t0_demo as D  # noqa: E402  (own file: panel, dark, marks, frame_img, font, FFMPEG, RAW)

TRAJ = {'NAIVE': OO + '/sys/naive', 'SYS_A0': OO + '/sys/belief3/SYS'}
COLS = ['real', 'frozen memory', 'base video model', 'naive physics', 'ours']


def item(sc, p):
    return '%s__L%d' % (sc.replace('/', '__'), {0: 3, 2: 5, 8: 11}[p])


def tpic(row, p, s, sc, f):
    return Path(OUT) / '_traj' / row / ('p%d' % p) / ('s%d' % s) / sc.replace('/', '__') / ('%05d.png' % f)


def cmd_traj(sc, p, samples):
    import t0_batch as TB
    p = int(p); samples = [int(x) for x in samples.split(',')]
    it = TB.item_paths(sc, p); look = [int(f) for f in np.load(it['seen'])['frames']]; tt = look[-1]
    rr = json.load(open(OO + '/T3/readout_real.json'))['frames'][sc]; cam = rr['camera']
    ed = Path(TB.T0) / '_export' / ('p%d' % p) / sc.split('/')[-1]
    assert (ed / 'look' / 'true.json').exists(), 'run t0_batch unit first (same export)'
    assert json.load(open(ed / 'look' / 'turn.json'))['t_turn'] == tt
    oids = json.load(open(ed / 'look' / 'true.json'))['object_ids']
    jobs = []
    for row, d in TRAJ.items():
        f = '%s/p%d/%s_K4_traj.npz' % (d, p, item(sc, p))
        if not os.path.exists(f):
            print('missing', f); continue
        z = np.load(f); frs = [int(x) for x in z['frames']]
        assert z['position'].shape[2] == len(oids)
        for s in samples:
            if row == 'NAIVE' and s != 0:
                continue
            for i, fr in enumerate(frs):
                if fr < tt:
                    continue
                o = tpic(row, p, s, sc, fr)
                if not o.exists():
                    jobs.append((o, {oids[k]: [*map(float, z['position'][s, i, k]), *map(float, z['quaternion'][s, i, k])] for k in range(len(oids))}))
    if not jobs:
        print('nothing to draw'); return
    import g2_render_gt as G2R
    G2R.set_env(sc)
    os.environ['RFR_SM_ASSETS'] = str(Path(TB.T0) / '_assets_stub' / ('scene_' + sc.split('/')[-1][-5:]))
    from rfr.gen3c_bridge import r_film
    t0 = time.time(); F = r_film.Film(str(ed), 'look'); ti = time.time() - t0; ts = []
    for o, poses in jobs:
        o.parent.mkdir(parents=True, exist_ok=True)
        t1 = time.time(); img, seen, obj = F.draw(poses, cam); ts.append(time.time() - t1)
        tmp = o.with_name(o.stem + '.tmp.png'); Image.fromarray(img).save(tmp); os.replace(tmp, o)
    print(sc, p, 'init %.0f s, %d pictures, median %.1f s' % (ti, len(ts), float(np.median(ts))), flush=True)
    with open(Path(OUT) / '_traj' / 'timing.jsonl', 'a') as fh:
        fh.write(json.dumps(dict(scene=sc, point=p, samples=samples, init_s=round(ti, 1), draw_s=[round(x, 2) for x in ts])) + '\n')


def inset(img, label):
    im = D.dark(''); w, h = int(D.PW * 0.72), int(D.PH * 0.72)
    im.paste(D.panel(img, (w, h)), ((D.PW - w) // 2, 34)); d = ImageDraw.Draw(im)
    tw = d.textlength(label, font=D.font(15)); d.text(((D.PW - tw) / 2, 8), label, fill=(230, 230, 120), font=D.font(15))
    tw = d.textlength('camera away', font=D.font(15)); d.text(((D.PW - tw) / 2, D.PH - 22), 'camera away', fill=(180, 180, 180), font=D.font(15))
    return im


def common(sc, p):
    sys.path.insert(0, B + '/deps/code/released-from-rest/src')
    import t0_batch as TB
    from readout2 import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json')); fr = rr['frames'][sc]
    cam, tr = fr['camera'], int(fr['t_return'])
    ids = sorted(int(k) for k in rr['pins'][sc])
    it = TB.item_paths(sc, p); look = [int(f) for f in np.load(it['seen'])['frames']]
    truth = {int(o['object']): int(o['outcome']) for o in json.load(open(OO + '/T2/scores/pins_p%d.json' % p))['pins']
             if o['method'] == 'FROZEN' and o['scene'] == sc}
    seq = g.Seq(sc); A = sm.Cam(seq, cam, int(fr['t_turn']))
    call = lambda img: {k: int(not v['stayed']) for k, v in read(np.asarray(img)[..., :3], A, ids)[0].items()}
    short = sc.split('/')[-1]
    rgb = lambda f: np.array(Image.open('%s/%s/%s/rgb/%05d.jpg' % (D.RAW, short, cam, f)))[..., :3]
    z = np.load('%s/data/gs_physics/converted/%s.npz' % (B, sc)); zf = [int(f) for f in z['frames']]
    pins_i = [i for i, o in enumerate(z['object_ids']) if int(o) in ids]   # the scored pins (readout_real "pins"; never the ball)
    gt_contact = None                                   # rule v2b (module docstring)
    for k in pins_i:
        vv = np.flatnonzero(z['valid'][:, k])
        if len(vv) == 0:
            continue
        d = np.linalg.norm(z['position'][vv, k] - z['position'][vv[0], k], axis=-1)
        j = np.flatnonzero(d > 0.02)
        if len(j):
            f = zf[vv[j[0]]]; gt_contact = f if gt_contact is None else min(gt_contact, f)
    contact = None
    if gt_contact is not None:
        lo, hi = max(gt_contact - 5, look[-1] + 1), min(gt_contact + 15, tr - 1)
        contact = (lo, hi) if lo <= hi else None
    rep = lambda f: 4 if contact and contact[0] <= f <= contact[1] else 1
    return dict(cam=cam, tr=tr, ids=ids, look=look, truth=truth, call=call, rgb=rgb, short=short, contact=contact, rep=rep,
                gt_contact=gt_contact)


def keep_old(paths):
    """rename existing outputs to *_v2a.* (never deleted); refuses when a *_v2a file exists already."""
    for q in paths:
        old = q.with_name(q.stem + '_v2a' + q.suffix)
        if q.exists():
            if old.exists():
                sys.exit('%s and %s both exist; nothing renamed' % (q, old))
            os.replace(q, old)


def fresh(td):
    td.mkdir(parents=True, exist_ok=True)
    for f in td.iterdir():          # frames left by an interrupted run
        f.unlink()
    return td


def encode(td, mp4):
    subprocess.run([D.FFMPEG, '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(td / '%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-crf', '23', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-threads', '1', str(mp4)], check=True)
    for f in td.iterdir():
        f.unlink()
    td.rmdir()


def traj_at(row, p, s, sc, f, look_end):
    """the trajectory picture at frame f (frames before the trajectory's first frame: none)."""
    q = tpic(row, p, s, sc, f)
    return Image.open(q) if q.exists() else None


def cmd_video(sc, p, reassemble=False):
    p = int(p); C = common(sc, p); look, tr, short = C['look'], C['tr'], C['short']
    mp4 = Path(OUT) / ('%s_p%d.mp4' % (short, p)); js = Path(OUT) / ('%s_p%d.json' % (short, p))
    if mp4.exists():
        if not reassemble:
            sys.exit('%s exists; not overwritten' % mp4)
        if js.exists() and json.load(open(js)).get('slow_rule') == 'v2b':
            sys.exit('%s already made with rule v2b' % mp4)
    need = [tpic('NAIVE', p, 0, sc, f) for f in range(look[-1], tr + 1)] + [tpic('SYS_A0', p, 0, sc, f) for f in range(look[-1], tr + 1)]
    miss = [str(x) for x in need if not x.exists()]
    if miss:
        sys.exit('missing %d trajectory pictures, e.g. %s' % (len(miss), miss[0]))
    vid = Path(OO) / 'jobs/run_video/clips' / ('p%d' % p) / sc.replace('/', '__') / 'seed0'
    meta = json.load(open(vid / 'meta.json')); assert int(meta['seed']) == 0 and not meta.get('lora')
    frozen = C['rgb'](look[-1]); real_ret = C['rgb'](tr)
    gens = [('frozen memory', frozen), ('base video model', np.array(Image.open(vid / 'readout_frame.png'))[..., :3]),
            ('naive physics', np.array(Image.open(tpic('NAIVE', p, 0, sc, tr)))[..., :3]), ('ours', np.array(Image.open(tpic('SYS_A0', p, 0, sc, tr)))[..., :3])]
    calls = {n: C['call'](im) for n, im in gens}; calls['real'] = C['call'](real_ret)
    td = fresh(Path(OUT) / '_frames' / ('%s_p%d' % (short, p)))
    n = [0]

    def emit(im, times):
        for _ in range(times):
            im.save(td / ('%05d.png' % n[0])); n[0] += 1
    for f in look:
        P = D.panel(C['rgb'](f)); emit(D.frame_img([(c, P) for c in COLS], 'phase 1: look (frame %d)' % f, note='slowed 4x' if C['rep'](f) > 1 else ''), C['rep'](f))
    fz = inset(frozen, 'belief: frozen memory')
    for f in range(look[-1] + 1, tr):
        cols = [('real (ground truth, not seen)', D.panel(C['rgb'](f))), ('frozen memory', fz), ('base video model', D.dark('camera away')),
                ('naive physics', inset(Image.open(tpic('NAIVE', p, 0, sc, f)), 'belief: naive physics, sample 0')),
                ('ours', inset(Image.open(tpic('SYS_A0', p, 0, sc, f)), 'belief: ours, sample 0'))]
        emit(D.frame_img(cols, 'phase 2: camera away (frame %d); insets = what each system believes, not seen by the camera' % f,
                         note='slowed 4x' if C['rep'](f) > 1 else ''), C['rep'](f))
    mk = [D.marks(calls['real'], C['truth'])] + [D.marks(calls[c], C['truth']) for c in COLS[1:]]
    emit(D.frame_img([('real (return frame)', D.panel(real_ret))] + [(c, D.panel(im)) for c, im in gens], 'phase 3: camera returns (frame %d)' % tr,
                     mk=mk, note='marks: read-out v2 call vs truth (tick = agrees, m = called moved)'), 60)
    if reassemble:
        keep_old([mp4, js])
    encode(td, mp4)
    json.dump(dict(scene=sc, point=p, look=look, t_return=tr, camera=C['cam'], slow_rule='v2b', gt_contact_frame=C['gt_contact'],
                   contact_frames=C['contact'], video_frames=n[0],
                   mp4_bytes=mp4.stat().st_size, calls_readout_v2=calls, truth=C['truth'], video_clip=str(vid)),
              open(js, 'w'), indent=1, default=int)
    print(mp4, n[0], 'frames', mp4.stat().st_size, 'bytes; slowed', C['contact'], flush=True)
    try:
        cmd_futures_png(sc, p, C)
    except SystemExit as e:
        print('futures png not made:', e, flush=True)


def endpic(row, p, s, sc, cam, tr):
    """end state at t_return: the trajectory's last picture, else the batch picture (same pose, same memory)."""
    q = tpic(row, p, s, sc, tr)
    if q.exists():
        return q, 'traj'
    q = Path(OO) / 'sys/t0' / row / ('p%d' % p) / ('s%d' % s) / sc.replace('/', '__') / str(cam) / ('%05d.png' % tr)
    return (q, 'sys/t0') if q.exists() else (None, None)


def cmd_futures_png(sc, p, C=None):
    p = int(p); C = C or common(sc, p); tr, short = C['tr'], C['short']
    ours = [endpic('SYS_A0', p, s, sc, C['cam'], tr) for s in range(4)]
    if any(q is None for q, _ in ours):
        sys.exit('SYS_A0 end pictures missing for %s +%d (samples %s)' % (short, p, [s for s in range(4) if ours[s][0] is None]))
    naive = [endpic('NAIVE', p, s, sc, C['cam'], tr) for s in range(4)]
    real_ret = C['rgb'](tr); calls = {'real': C['call'](real_ret)}
    fut = [('real return frame', D.panel(real_ret))]; fm = [D.marks(calls['real'], C['truth'])]
    for s, (q, _) in enumerate(ours):
        im = np.array(Image.open(q))[..., :3]; calls['ours_s%d' % s] = C['call'](im)
        fut.append(('ours, sample %d' % s, D.panel(im))); fm.append(D.marks(calls['ours_s%d' % s], C['truth']))
    rows = [D.frame_img(fut, '%s +%d: several futures at the return frame %d (scene-memory renderer; read-out v2 marks vs truth)' % (short, p, tr), mk=fm)]
    if all(q is not None for q, _ in naive):
        nf = [('', D.dark('naive physics'))]; nm = [None]
        for s, (q, _) in enumerate(naive):
            im = np.array(Image.open(q))[..., :3]; calls['naive_s%d' % s] = C['call'](im)
            nf.append(('naive physics, sample %d' % s, D.panel(im))); nm.append(D.marks(calls['naive_s%d' % s], C['truth']))
        rows.append(D.frame_img(nf, 'second row: naive physics samples 0-3 (same renderer, same read-out)', mk=nm))
    W = rows[0].width; im = Image.new('RGB', (W, sum(r.height for r in rows)), (255, 255, 255)); y = 0
    for r in rows:
        im.paste(r, (0, y)); y += r.height
    out = Path(OUT) / ('%s_p%d_futures.png' % (short, p)); tmp = out.with_name(out.stem + '.tmp.png'); im.save(tmp); os.replace(tmp, out)
    json.dump(dict(scene=sc, point=p, t_return=tr, camera=C['cam'], ours=[str(q) for q, _ in ours],
                   naive=[str(q) for q, _ in naive] if len(rows) > 1 else None, calls_readout_v2=calls, truth=C['truth']),
              open(Path(OUT) / ('%s_p%d_futures.json' % (short, p)), 'w'), indent=1, default=int)
    print(out, 'rows', len(rows), flush=True)


def cmd_futures(sc, p, reassemble=False):
    p = int(p); C = common(sc, p); look, tr, short = C['look'], C['tr'], C['short']
    mp4 = Path(OUT) / ('%s_p%d_futures.mp4' % (short, p)); js = Path(OUT) / ('%s_p%d_futures_mp4.json' % (short, p))
    if mp4.exists():
        if not reassemble:
            sys.exit('%s exists; not overwritten' % mp4)
        if js.exists() and json.load(open(js)).get('slow_rule') == 'v2b':
            sys.exit('%s already made with rule v2b' % mp4)
    miss = [(s, f) for s in range(4) for f in range(look[-1], tr + 1) if not tpic('SYS_A0', p, s, sc, f).exists()]
    if miss:
        sys.exit('missing %d trajectory pictures, e.g. sample %d frame %d' % (len(miss), *miss[0]))
    td = fresh(Path(OUT) / '_frames' / ('%s_p%d_fut' % (short, p)))
    n = [0]
    tit = ['real'] + ['ours, sample %d' % s for s in range(4)]

    def emit(im, times):
        for _ in range(times):
            im.save(td / ('%05d.png' % n[0])); n[0] += 1
    for f in look:
        P = D.panel(C['rgb'](f)); emit(D.frame_img([(t, P) for t in tit], 'look (frame %d)' % f), C['rep'](f))
    for f in range(look[-1] + 1, tr):
        cols = [('real (ground truth, not seen)', D.panel(C['rgb'](f)))] + [(tit[s + 1] + ' (belief)', D.panel(Image.open(tpic('SYS_A0', p, s, sc, f)))) for s in range(4)]
        emit(D.frame_img(cols, 'camera away (frame %d): four sampled futures of ours, drawn by the scene-memory renderer' % f,
                         note='slowed 4x' if C['rep'](f) > 1 else ''), C['rep'](f))
    ims = [np.array(Image.open(tpic('SYS_A0', p, s, sc, tr)))[..., :3] for s in range(4)]
    real_ret = C['rgb'](tr)
    mk = [D.marks(C['call'](real_ret), C['truth'])] + [D.marks(C['call'](im), C['truth']) for im in ims]
    emit(D.frame_img([('real (return frame)', D.panel(real_ret))] + [(tit[s + 1], D.panel(ims[s])) for s in range(4)],
                     'camera returns (frame %d)' % tr, mk=mk, note='marks: read-out v2 call vs truth'), 60)
    if reassemble:
        keep_old([mp4, js])
    encode(td, mp4)
    json.dump(dict(scene=sc, point=p, slow_rule='v2b', gt_contact_frame=C['gt_contact'], slowed_frames=C['contact'], video_frames=n[0],
                   mp4_bytes=mp4.stat().st_size, rows='real | SYS_A0 samples 0-3 (naive physics trajectories are drawn for sample 0 only)'),
              open(js, 'w'), indent=1, default=int)
    print(mp4, n[0], 'frames', mp4.stat().st_size, 'bytes; slowed', C['contact'], flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    sc = a[1] if '/' in a[1] else 'bowling/train/' + a[1]
    if a[0] == 'traj':
        cmd_traj(sc, a[2], a[3])
    elif a[0] == 'video':
        cmd_video(sc, a[2], '--reassemble' in a)
    elif a[0] == 'futures':
        cmd_futures(sc, a[2], '--reassemble' in a)
    elif a[0] == 'futures_png':
        cmd_futures_png(sc, a[2])
