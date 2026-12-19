"""T0 Part 2 (cards/T0_renderer_tier0.md): Tier 0 five-column comparison videos and "several futures" strips. CPU only.
Recordings by the fixed rule: indices 0, 10, 20, 30, 40, 50 of the sorted dev list (T3/readout_real.json "frames"); a recording that
cannot be made is replaced by the next index (logged in demo/tier0/selection.json).
Columns: real | frozen memory | base video model | naive physics | ours
  phase 1 "look": the real look frames of the point (seen file frames: +0 3, +2 5, +8 11) in every column.
  phase 2 "camera away": real plays the recording (labelled "ground truth, not seen"); the others show a dark "camera away" panel.
  phase 3 "camera returns" (held 2 s): real = the real return frame; frozen memory = the last look frame; base video model = the
    read-out frame of the base VACE-1.3B clip, seed 0 (jobs/run_video/clips/p{k}/<scene>/seed0/readout_frame.png); naive physics =
    NAIVE sample 0 and ours = SYS sample 0, both drawn by the scene-memory renderer (sys/t0, code/t0_batch.py).
  Under each column except real in phase 3: each scored pin's read-out call (E3 rule, same A frame as on real frames) against the
    truth (FROZEN outcome, T2/scores/pins_p{k}.json): green tick = call equals truth, red cross = differs; "m" = called moved.
Timing: 30 fps, one recording frame per video frame (the recording is 30 fps), except the CONTACT part, slowed 4x (each frame
  shown 4 times): the frames from the first to the last frame in which any pin's labelled position changed by more than 2 mm from the
  previous frame (converted labels), within the frames shown.
    python t0_demo.py <scene> <point>     -> demo/tier0/<scene>_p{k}.mp4 and _futures.png
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
T0 = OO + '/sys/t0'
OUT = OO + '/demo/tier0'
RAW = B + '/data/gs_physics/raw_extracted/dataset/bowling'
FFMPEG = '/pscratch/sd/b/bobby/rfr_b/env/video/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'   # /usr/bin/ffmpeg has no libx264
sys.path.insert(0, B + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(0, B + '/deps/code/released-from-rest/src')
sys.path.insert(0, OO + '/code'); sys.path.insert(0, B + '/deps/code/rfr-v2-stage0')
PW, PH = 384, 288          # panel size (640 x 480 scaled by 0.6)
TITLE_H, MARK_H = 34, 40
COLS = ['real', 'frozen memory', 'base video model', 'naive physics', 'ours']


def font(n):
    return ImageFont.load_default(size=n)


def panel(img, size=(PW, PH)):
    return Image.fromarray(img).convert('RGB').resize(size, Image.BILINEAR) if isinstance(img, np.ndarray) else img.convert('RGB').resize(size, Image.BILINEAR)


def dark(text):
    im = Image.new('RGB', (PW, PH), (22, 22, 26)); d = ImageDraw.Draw(im)
    w = d.textlength(text, font=font(26)); d.text(((PW - w) / 2, PH / 2 - 14), text, fill=(200, 200, 200), font=font(26))
    return im


def marks(calls, truth):
    """strip of 'id tick/cross' for each scored pin; calls/truth: {obj: 0/1}."""
    im = Image.new('RGB', (PW, MARK_H), (255, 255, 255)); d = ImageDraw.Draw(im)
    ks = [k for k in sorted(calls) if k in truth]
    if not ks:
        return im
    step = min(PW / len(ks), 48)
    for i, k in enumerate(ks):
        x = 4 + i * step; ok = calls[k] == truth[k]
        d.text((x, 3), '%d%s' % (k, 'm' if calls[k] else ''), fill=(0, 0, 0), font=font(13))
        cx, cy = x + 10, 28
        if ok:
            d.line([(cx - 7, cy), (cx - 2, cy + 6), (cx + 8, cy - 7)], fill=(0, 150, 0), width=3)
        else:
            d.line([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=(200, 0, 0), width=3); d.line([(cx - 6, cy + 6), (cx + 6, cy - 6)], fill=(200, 0, 0), width=3)
    return im


def frame_img(cols, phase, mk=None, note=''):
    W = PW * len(cols); im = Image.new('RGB', (W, TITLE_H + PH + MARK_H + 24), (255, 255, 255)); d = ImageDraw.Draw(im)
    for i, (t, p) in enumerate(cols):
        w = d.textlength(t, font=font(18)); d.text((i * PW + (PW - w) / 2, 6), t, fill=(0, 0, 0), font=font(18))
        im.paste(p, (i * PW, TITLE_H))
        if mk and mk[i] is not None:
            im.paste(mk[i], (i * PW, TITLE_H + PH))
    d.text((6, TITLE_H + PH + MARK_H + 3), phase + ('   ' + note if note else ''), fill=(60, 60, 60), font=font(15))
    return im


def main(sc, p):
    p = int(p)
    from readout_rule import read
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    import egb as E
    rr = json.load(open(OO + '/T3/readout_real.json')); fr = rr['frames'][sc]
    cam, tr, t_read = fr['camera'], int(fr['t_return']), int(fr['t_turn'])
    ids = sorted(int(k) for k in rr['pins'][sc])
    it = E.items_for(p)[sc]; look = [int(f) for f in np.load(it['seen'])['frames']]
    truth = {int(o['object']): int(o['outcome']) for o in json.load(open(OO + '/T2/scores/pins_p%d.json' % p))['pins']
             if o['method'] == 'FROZEN' and o['scene'] == sc}
    sn = sc.replace('/', '__'); short = sc.split('/')[-1]
    rgb = lambda f: np.array(Image.open('%s/%s/%s/rgb/%05d.jpg' % (RAW, short, cam, f)))[..., :3]
    pic = lambda row, s: Path(T0) / row / ('p%d' % p) / ('s%d' % s) / sn / str(cam) / ('%05d.png' % tr)
    vid = Path(OO) / 'jobs/run_video/clips' / ('p%d' % p) / sn / 'seed0'
    need = [pic('NAIVE', 0), pic('SYS', 0), vid / 'readout_frame.png'] + [pic('SYS', s) for s in range(4)]
    miss = [str(x) for x in need if not x.exists()]
    if miss:
        sys.exit('missing: %s' % miss)
    meta = json.load(open(vid / 'meta.json')); assert int(meta['seed']) == 0 and not meta.get('lora'), meta.get('lora')
    seq = g.Seq(sc); A = sm.Cam(seq, cam, t_read)
    call = lambda img: {k: int(not v['stayed']) for k, v in read(np.asarray(img)[..., :3], A, ids)[0].items()}
    real_ret = rgb(tr); frozen = rgb(look[-1])
    gens = [('frozen memory', frozen), ('base video model', np.array(Image.open(vid / 'readout_frame.png'))[..., :3]),
            ('naive physics', np.array(Image.open(pic('NAIVE', 0)))[..., :3]), ('ours', np.array(Image.open(pic('SYS', 0)))[..., :3])]
    calls = {n: call(im) for n, im in gens}; calls['real'] = call(real_ret)
    # contact span by the labels
    z = np.load('%s/data/gs_physics/converted/%s.npz' % (B, sc)); zf = [int(f) for f in z['frames']]
    pins_i = [i for i, o in enumerate(z['object_ids']) if seq.types.get(int(o)) != 'ball']
    shown = list(range(look[0], tr + 1))
    moving = []
    for f in shown[1:]:
        if f in zf and f - 1 in zf:
            a, b = zf.index(f - 1), zf.index(f)
            ok = z['valid'][a, pins_i] & z['valid'][b, pins_i]
            dd = np.linalg.norm(z['position'][b, pins_i] - z['position'][a, pins_i], axis=-1)[ok]
            if (dd > 0.002).any():
                moving.append(f)
    contact = (min(moving), max(moving)) if moving else None
    rep = lambda f: 4 if contact and contact[0] <= f <= contact[1] else 1
    td = Path(OUT) / '_frames' / ('%s_p%d' % (short, p)); td.mkdir(parents=True, exist_ok=True)
    n = 0

    def emit(im, times):
        nonlocal n
        for _ in range(times):
            im.save(td / ('%05d.png' % n)); n += 1
    for f in look:
        P = panel(rgb(f)); emit(frame_img([(c, P) for c in COLS], 'phase 1: look (frame %d)' % f, note='slowed 4x' if rep(f) > 1 else ''), rep(f))
    away = dark('camera away')
    for f in range(look[-1] + 1, tr):
        emit(frame_img([('real (ground truth, not seen)', panel(rgb(f)))] + [(c, away) for c in COLS[1:]],
                       'phase 2: camera away (frame %d)' % f, note='slowed 4x' if rep(f) > 1 else ''), rep(f))
    mk = [marks(calls['real'], truth)] + [marks(calls[c], truth) for c in COLS[1:]]
    last = frame_img([('real (return frame)', panel(real_ret))] + [(c, panel(im)) for c, im in gens], 'phase 3: camera returns (frame %d)' % tr,
                     mk=mk, note='marks: read-out call vs truth (tick = agrees, m = called moved)')
    emit(last, 60)
    Path(OUT).mkdir(parents=True, exist_ok=True)
    mp4 = Path(OUT) / ('%s_p%d.mp4' % (short, p))
    if mp4.exists():
        sys.exit('%s exists; not overwritten' % mp4)
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(td / '%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-crf', '23', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-threads', '1', str(mp4)], check=True)
    for f in td.iterdir():
        f.unlink()
    td.rmdir()
    # several futures
    fut = [('real return frame', panel(real_ret))] + [('ours, sample %d' % s, panel(Image.open(pic('SYS', s)))) for s in range(4)]
    fm = [marks(calls['real'], truth)] + [marks(call(np.array(Image.open(pic('SYS', s)))), truth) for s in range(4)]
    frame_img(fut, '%s +%d: several futures (SYS samples 0-3, scene-memory renderer)' % (short, p), mk=fm).save(Path(OUT) / ('%s_p%d_futures.png' % (short, p)))
    info = dict(scene=sc, point=p, look=look, t_return=tr, camera=cam, contact_frames=contact, video_frames=n, mp4_bytes=mp4.stat().st_size,
                calls=calls, truth=truth, video_clip=str(vid), naive=str(pic('NAIVE', 0)), ours=str(pic('SYS', 0)))
    json.dump(info, open(Path(OUT) / ('%s_p%d.json' % (short, p)), 'w'), indent=1, default=int)
    print(mp4, n, 'frames', mp4.stat().st_size, 'bytes, contact', contact)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
