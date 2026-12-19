"""DK2 addendum 3 (owner's METHOD ORDER, decision C48 "Demo"): demo videos with plain-English on-screen text, large enough for a
phone, and no internal codes. Assembly only: it reads the trajectory pictures drawn by dk1_demo.py / dk2_demo.py (same
scene-memory renderer, same npz states, same slow-motion rule v2b) and draws nothing new. New files only, demo/dk1/videos_v3/.
    python dk3_demo.py video <scene> <point>    comparison wall: composite (real | frozen memory | base video model | naive physics |
                                                 our method) + 5 column files, + .json
    python dk3_demo.py futures <scene> <point>  "which future is real": real | our method's four futures; the future that matches the
                                                 real outcome is framed green; "none of the four matches" when true; composite + 5
                                                 column files, + .json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import dk1_demo as K1  # noqa: E402  (tpic, states, truth_a6, full)
T2, D = K1.T2, K1.D

OO = K1.OO
OUT = Path(OO) / 'demo/dk1'
VD = OUT / 'videos_v4'             # DK2 addendum 5 (V23 fixes (a), (b)): v3 videos stay in videos_v3 (superseded)
PW, PH = D.PW, D.PH
TH, MH, LH = 74, 58, 26            # header height, mark strip height, bottom line height
HF, MF, BF = 20, 17, 19            # fonts: header, marks, bottom lines
GREEN, RED, GREY = (0, 130, 0), (180, 0, 0), (110, 110, 110)
HEAD = ['real video', 'frozen memory\n(last frame seen)', 'base video model\n(VACE-1.3B, seed 0,\none held frame)',
        'naive physics\n(scene-memory render)', 'our method: scene-memory\nrender of a sampled state\n(no video model)']
SHORT = ['real', 'frozen', 'basevideo', 'naive', 'ours']
SLOWTXT = 'slow motion 4x (timed from the real contact)'
# DK2 addendum 9 (b): phone composites name the base model and our renderer in the look phase, and time the slow motion
QBASE = ['camera away', 'VACE-1.3B,', 'seed 0']
QOURS = 'Our method: scene-memory render, no video model.'
QSLOW = ' Slow motion 4x, timed from the real contact.'


def font(n):
    return D.font(n)


def wrap(text, width, f):
    d = ImageDraw.Draw(Image.new('RGB', (8, 8))); out = []
    for para in text.split('\n'):
        line = ''
        for w in para.split(' '):
            t = (line + ' ' + w).strip()
            if d.textlength(t, font=f) <= width - 12 or not line:
                line = t
            else:
                out.append(line); line = w
        out.append(line)
    return out


def strip(lines):
    """lines: [(text, colour)]"""
    im = Image.new('RGB', (PW, MH), (255, 255, 255)); d = ImageDraw.Draw(im); y = 3
    for t, c in lines:
        for l in wrap(t, PW, font(MF)):
            d.text((6, y), l, fill=c, font=font(MF)); y += 20
    return im


def marks(calls, truth):
    im = Image.new('RGB', (PW, MH), (255, 255, 255)); d = ImageDraw.Draw(im)
    ks = [k for k in sorted(calls) if k in truth]
    step = min(PW / max(len(ks), 1), 48)
    for i, k in enumerate(ks):
        x = 3 + i * step; ok = calls[k] == truth[k]
        d.text((x, 2), '%d%s' % (k, 'm' if calls[k] else ''), fill=(0, 0, 0), font=font(16))
        cx, cy = x + 11, 38
        if ok:
            d.line([(cx - 8, cy), (cx - 2, cy + 7), (cx + 9, cy - 8)], fill=GREEN, width=4)
        else:
            d.line([(cx - 7, cy - 7), (cx + 7, cy + 7)], fill=RED, width=4); d.line([(cx - 7, cy + 7), (cx + 7, cy - 7)], fill=RED, width=4)
    return im


def frame(cols, bottom, mk=None, border=None):
    """cols: [(header, panel)]; bottom: [(text, colour)] lines wrapped to the frame width; border: {column index: colour}."""
    W = PW * len(cols); f = font(BF)
    bl = [(l, c) for t, c in bottom for l in wrap(t, W, f)]
    nb = 3 if len(cols) > 1 else 10                    # fixed height: every frame of one video has the same size
    assert len(bl) <= nb, (len(bl), bl)
    im = Image.new('RGB', (W, TH + PH + MH + 8 + LH * nb), (255, 255, 255)); d = ImageDraw.Draw(im)
    for i, (h, p) in enumerate(cols):
        ls = h.split('\n'); y0 = (TH - 22 * len(ls)) / 2
        for j, l in enumerate(ls):
            w = d.textlength(l, font=font(HF)); d.text((i * PW + (PW - w) / 2, y0 + j * 22), l, fill=(0, 0, 0), font=font(HF))
        im.paste(p, (i * PW, TH))
        if border and i in border:
            d.rectangle([i * PW + 2, TH + 2, i * PW + PW - 3, TH + PH - 3], outline=border[i], width=6)
        if mk and mk[i] is not None:
            im.paste(mk[i], (i * PW, TH + PH))
    for j, (l, c) in enumerate(bl):
        d.text((8, TH + PH + MH + 6 + j * LH), l, fill=c, font=f)
    return im


def inset(img, label):
    im = D.dark(''); w, h = int(PW * 0.74), int(PH * 0.74)
    im.paste(D.panel(img, (w, h)), ((PW - w) // 2, 38)); d = ImageDraw.Draw(im)
    tw = d.textlength(label, font=font(18)); d.text(((PW - tw) / 2, 8), label, fill=(240, 240, 130), font=font(18))
    tw = d.textlength('camera away', font=font(18)); d.text(((PW - tw) / 2, PH - 28), 'camera away', fill=(190, 190, 190), font=font(18))
    return im


def dark2(lines):
    im = Image.new('RGB', (PW, PH), (22, 22, 26)); d = ImageDraw.Draw(im)
    for j, t in enumerate(lines):
        w = d.textlength(t, font=font(24)); d.text(((PW - w) / 2, PH / 2 - 16 * len(lines) + j * 32), t, fill=(200, 200, 200), font=font(24))
    return im


def pinwords(ids):
    ids = list(ids)
    return 'no pin' if not ids else ('pin %d' % ids[0] if len(ids) == 1 else 'pins ' + ', '.join(str(k) for k in ids))


# phone form (V23 (b)): 1080 px wide, two rows of 360x270 panels (3 on top, 2 below), text drawn ON the panels' top and bottom bands,
# at most 3 lines under the panels; every letter is at least 1/18 of the frame height (asserted).
QW, QH, QF, QL = 360, 270, 40, 46
QFRAME_H = 2 * QH + 12 + 3 * QL + 8
assert QF >= QFRAME_H / 18.0, (QF, QFRAME_H)
QPOS = [(0, 0), (360, 0), (720, 0), (180, 270), (540, 270)]
NB = 3                                       # lines under the panels


def set_phone4():
    """DK2 addendum 10: four-futures phones carry one more bottom line (whose futures these are); the frame grows to 752 px and
    every letter to 42 px so that text stays at least 1/18 of the frame height."""
    global QF, QL, QFRAME_H, NB
    QF, QL, NB = 42, 48, 4
    QFRAME_H = 2 * QH + 12 + NB * QL + 8
    assert QF >= QFRAME_H / 18.0, (QF, QFRAME_H)


OWN4 = 'Our method\'s futures (scene-memory render, no video model)'
QW4 = '% = share of our method\'s belief.'


def pdark(lines):
    im = Image.new('RGB', (QW, QH), (22, 22, 26)); d = ImageDraw.Draw(im); f = font(QF)
    for j, t in enumerate(lines):
        w = d.textlength(t, font=f); d.text(((QW - w) / 2, QH / 2 - QL * len(lines) / 2 + j * QL), t, fill=(210, 210, 210), font=f)
    return im


def fit3(bottom):
    """phone bottom lines: drop trailing explanatory lines (the weight legend) while the wrapped text needs more than 3 lines; the
    legend stays on the frames where it fits and in the wide video (DK2 addendum 9 (b): the slow-motion note is longer now)."""
    f = font(QF); b = list(bottom)
    while len(b) > 1 and sum(len(wrap(t, 1080 - 8, f)) for t, _ in b) > NB:
        b.pop()
    return b


def phone(cols, bottom, border=None):
    """cols: [(header, picture (PIL or array; dark panels from pdark), band [(text, colour)])]."""
    from PIL import Image as I_
    im = I_.new('RGB', (1080, QFRAME_H), (255, 255, 255)); f = font(QF)
    for i, (h, pic, band) in enumerate(cols):
        x, y = QPOS[i]
        p = pic if isinstance(pic, I_.Image) else I_.fromarray(np.asarray(pic)[..., :3])
        p = p.convert('RGB').resize((QW, QH), I_.BICUBIC).convert('RGBA')
        ov = I_.new('RGBA', (QW, QH), (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        hl = wrap(h, QW, f); d.rectangle([0, 0, QW, QL * len(hl) + 6], fill=(0, 0, 0, 165))
        for j, l in enumerate(hl):
            w = d.textlength(l, font=f); d.text(((QW - w) / 2, 2 + j * QL), l, fill=(255, 255, 255), font=f)
        bl = [(l, c) for t, c in band for l in wrap(t, QW, f)]
        if bl:
            y0 = QH - QL * len(bl) - 6; d.rectangle([0, y0, QW, QH], fill=(255, 255, 255, 215))
            for j, (l, c) in enumerate(bl):
                d.text((8, y0 + 2 + j * QL), l, fill=c, font=f)
        assert len(hl) * QL + len(bl) * QL < QH - 60, (h, band)
        p = I_.alpha_composite(p, ov).convert('RGB')
        if border and i in border:
            ImageDraw.Draw(p).rectangle([3, 3, QW - 4, QH - 4], outline=border[i], width=8)
        im.paste(p, (x, y))
    d = ImageDraw.Draw(im); bl = [(l, c) for t, c in bottom for l in wrap(t, 1080 - 8, f)]
    assert len(bl) <= NB, bl
    for j, (l, c) in enumerate(bl):
        d.text((10, 2 * QH + 10 + j * QL), l, fill=c, font=f)
    return im


class Out:
    """the composite, the phone form (composite_phone) and one file per column, built from the same frames."""
    def __init__(self, name, n):
        if PHONEONLY:                               # DK2 addendum 9 (b): re-assemble only the phone composite
            self.tds = [T2.fresh(OUT / '_frames_v4' / (name + '_phone'))]; self.n = 0; self.k = 0; return
        self.tds = [T2.fresh(OUT / '_frames_v4' / name), T2.fresh(OUT / '_frames_v4' / (name + '_phone'))] + \
                   [T2.fresh(OUT / '_frames_v4' / ('%s_c%d' % (name, i))) for i in range(n)]
        self.n = 0; self.k = n

    def put(self, cols, bottom, mk=None, border=None, times=1, col_bottom=None, phone_im=None):
        assert phone_im is not None
        ims = [phone_im] if PHONEONLY else [frame(cols, bottom, mk, border), phone_im]
        cb = col_bottom if col_bottom is not None else bottom
        for i in range(self.k):
            ims.append(frame([cols[i]], cb, [mk[i]] if mk else None, {0: border[i]} if border and i in border else None))
        first = self.n
        for t in range(times):                      # repeats are hard links of the first copy (same bytes, no re-encode of the PNG)
            for td, im in zip(self.tds, ims):
                if t == 0:
                    im.save(td / ('%05d.png' % self.n))
                else:
                    os.link(td / ('%05d.png' % first), td / ('%05d.png' % self.n))
            self.n += 1

    def encode(self, outs):
        if PHONEONLY:
            outs = [outs[1]]
        for td, o in zip(self.tds, outs):
            T2.encode(td, o)


def endpic(row, p, s, sc, tr, cam):
    """DK2 addendum 4: return-frame picture from the scene-memory batch (sys/t0; SYSM futures 2-4 by code/t0m_batch.py, reported
    pixel-identical to this worker's own pictures). Used only when this worker has not drawn the trajectory."""
    t0 = Path(OO) / 'sys/t0'; d = sc.replace('/', '__')
    if row in ('SYS_A0', 'NAIVE'):
        assert s == 0
        f = t0 / row / ('p%d' % p) / 's0' / d / str(cam) / ('%05d.png' % tr)
    else:
        f = t0 / 'SYSM' / ('p%d' % p) / ('s%d' % s) / d / str(cam) / ('%05d.png' % tr)
    assert f.exists(), f
    return f


def away_mode(rows, p, sc, look, tr):
    """'trajectory' when every look-away picture of these (row, sample) exists, else 'end-only' (needs the sys/t0 end pictures)."""
    ok = all(K1.tpic(r, p, s, sc, f).exists() for r, s in rows for f in range(look[-1], tr + 1))
    return 'trajectory' if ok else 'end-only'


AWAY_END = ['camera away', '(not drawn yet)']


def upgrade(js, mode):
    """an existing end-only video (my own, made from the sys/t0 end pictures) is replaced once the trajectory pictures exist."""
    return js.exists() and json.load(open(js)).get('away_phase') == 'end-only' and mode == 'trajectory'


def ids_list(ids):
    return ', '.join(str(k) for k in ids) if ids else 'none'


def cmd_video(sc, p):
    p = int(p); C = T2.common(sc, p); look, tr, short = C['look'], C['tr'], C['short']; tpic = K1.tpic
    VD.mkdir(parents=True, exist_ok=True)
    mp4 = VD / ('%s_p%d.mp4' % (short, p))
    mode = away_mode([('NAIVE', 0), ('SYS_A0', 0)], p, sc, look, tr)
    if PHONEONLY:
        assert mode == 'trajectory' and mp4.exists(), ('phone-only needs a drawn video', mp4, mode)
    elif mp4.exists() and not upgrade(VD / ('%s_p%d.json' % (short, p)), mode):
        sys.exit('%s exists' % mp4)
    if mode != 'trajectory' and ENDONLY is False:
        sys.exit('missing trajectory pictures (run with "end" for an end-only video)')
    if mode == 'trajectory':
        epic = lambda r: tpic(r, p, 0, sc, tr)
    else:
        epic = lambda r: endpic(r, p, 0, sc, tr, C['cam'])
    st = K1.states(sc, p); truth = C['truth']; ids = sorted(truth)
    vid = Path(OO) / 'jobs/run_video/clips' / ('p%d' % p) / sc.replace('/', '__') / 'seed0'
    meta = json.load(open(vid / 'meta.json')); assert int(meta['seed']) == 0 and not meta.get('lora')
    frozen = C['rgb'](look[-1]); real_ret = C['rgb'](tr)
    pics = [frozen, np.array(Image.open(vid / 'readout_frame.png'))[..., :3],
            np.array(Image.open(epic('NAIVE')))[..., :3], np.array(Image.open(epic('SYS_A0')))[..., :3]]
    calls = {'naive physics': {k: st['naive0'][k] for k in ids if k in st['naive0']}, 'our method': {k: st['futures'][0][k] for k in ids if k in st['futures'][0]}}
    O = Out('%s_p%d' % (short, p), 5)
    slow = lambda f: [(SLOWTXT, GREY)] if C['rep'](f) > 1 else []
    qslow = lambda f: QSLOW if C['rep'](f) > 1 else ''
    QH_ = ['real video', 'frozen memory', 'base video model', 'naive physics', 'our method']
    for f in look:
        P = D.panel(C['rgb'](f))
        O.put([(h, P) for h in HEAD], [('1. The camera sees the start (frame %d).' % f, (0, 0, 0))] + slow(f), times=C['rep'](f),
              phone_im=phone([(h, C['rgb'](f), []) for h in QH_], [('1. The camera sees the start.' + qslow(f), (0, 0, 0))]))
    fz = inset(frozen, 'what it believes now')
    for f in range(look[-1] + 1, tr):
        qb = fit3([('2. The camera looks away.' + qslow(f), (0, 0, 0)), (QOURS, GREY)])
        if mode == 'trajectory':
            cols = [('real video\n(hidden from the methods)', D.panel(C['rgb'](f))), (HEAD[1], fz), (HEAD[2], dark2(['camera away', '(model clip not shown)'])),
                    (HEAD[3], inset(Image.open(tpic('NAIVE', p, 0, sc, f)), 'what it believes now')),
                    (HEAD[4], inset(Image.open(tpic('SYS_A0', p, 0, sc, f)), 'what it believes now'))]
            ph = phone([('real (hidden)', C['rgb'](f), []), (QH_[1], frozen, [('still the last frame', (0, 0, 0))]),
                        (QH_[2], pdark(QBASE), []),
                        (QH_[3], Image.open(tpic('NAIVE', p, 0, sc, f)), [('what it believes', (0, 0, 0))]),
                        (QH_[4], Image.open(tpic('SYS_A0', p, 0, sc, f)), [('what it believes', (0, 0, 0))])], qb)
            O.put(cols, [('2. The camera looks away (frame %d). Each panel shows what that method believes.' % f, (0, 0, 0))] + slow(f), times=C['rep'](f),
                  phone_im=ph)
        else:
            cols = [('real video\n(hidden from the methods)', D.panel(C['rgb'](f))), (HEAD[1], fz), (HEAD[2], dark2(['camera away', '(model clip not shown)'])),
                    (HEAD[3], dark2(AWAY_END)), (HEAD[4], dark2(AWAY_END))]
            ph = phone([('real (hidden)', C['rgb'](f), []), (QH_[1], frozen, [('still the last frame', (0, 0, 0))]),
                        (QH_[2], pdark(QBASE), []), (QH_[3], pdark(['not drawn']), []), (QH_[4], pdark(['not drawn']), [])], qb)
            O.put(cols, [('2. The camera looks away (frame %d). In this video the look-away is not drawn; only the return is.' % f, (0, 0, 0))] + slow(f),
                  times=C['rep'](f), phone_im=ph)
    mk = [strip([('really moved: %s' % pinwords([k for k in ids if truth[k]]), (0, 0, 0))]),
          strip([('no prediction to mark', GREY)]), strip([('one held frame of the clip;', GREY), ('not marked', GREY)]),
          marks(calls['naive physics'], truth), marks(calls['our method'], truth)]
    note = [('3. The camera returns (frame %d).' % tr, (0, 0, 0)),
            ('Tick = the predicted state agrees with what really happened (m = predicted to move). Ticks judge the simulated state, not the picture.', GREY)]
    right = lambda c: sum(c[k] == truth[k] for k in c if k in truth)
    nmark = lambda c: sum(1 for k in c if k in truth)
    ph = phone([(QH_[0], real_ret, [('moved: %s' % pinwords([k for k in ids if truth[k]]), (0, 0, 0))]),
                (QH_[1], frozen, [('no prediction', GREY)]), (QH_[2], pics[1], [('one held frame', GREY)]),
                (QH_[3], pics[2], [('%d of %d pins right' % (right(calls['naive physics']), nmark(calls['naive physics'])), (0, 0, 0))]),
                (QH_[4], pics[3], [('%d of %d pins right' % (right(calls['our method']), nmark(calls['our method'])), (0, 0, 0))])],
               [('3. The camera returns.', (0, 0, 0)), ('"Right" is judged on the simulated state, not on the picture.', GREY)])
    O.put([('real video\n(camera returns)', D.panel(real_ret))] + [(HEAD[i + 1], D.panel(im)) for i, im in enumerate(pics)], note, mk=mk, times=60,
          phone_im=ph)
    outs = [mp4, VD / ('%s_p%d_composite_phone.mp4' % (short, p))] + [VD / ('%s_p%d_col%d_%s.mp4' % (short, p, i + 1, SHORT[i])) for i in range(5)]
    O.encode(outs)
    if PHONEONLY:
        print(outs[1], O.n, 'frames (phone only)', flush=True); return
    json.dump(dict(scene=sc, point=p, look=list(look), t_return=tr, camera=C['cam'], slow_rule='v2b', slow_factor=4, gt_contact_frame=C['gt_contact'],
                   slowed_frames=C['contact'], video_frames=O.n, fps=30, files=[o.name for o in outs], headers=HEAD, away_phase=mode,
                   truth=truth, state_calls={'naive physics': calls['naive physics'], 'ours': calls['our method']},
                   sources=dict(ours='sys/belief3/SYS sample 0 = sys/belief3/SYSM future 1 (member %d)' % st['member_index'][0],
                                naive='sys/naive sample 0 (member %d)' % st['naive_member'], base_video=str(vid),
                                pictures=[str(epic('SYS_A0')), str(epic('NAIVE'))])),
              open(VD / ('%s_p%d.json' % (short, p)), 'w'), indent=1, default=int)
    print(mp4, O.n, 'frames', flush=True)


def cmd_futures(sc, p):
    set_phone4()                                 # DK2 addendum 10 (one process per command: the five-view phone keeps 40 px / 3 lines)
    p = int(p); C = T2.common(sc, p); look, tr, short = C['look'], C['tr'], C['short']; tpic = K1.tpic
    VD.mkdir(parents=True, exist_ok=True)
    mp4 = VD / ('%s_p%d_futures.mp4' % (short, p))
    src = [('SYS_A0', 0)] + [('SYSM', s) for s in (1, 2, 3)]
    mode = away_mode(src, p, sc, look, tr)
    if PHONEONLY:
        assert mode == 'trajectory' and mp4.exists(), ('phone-only needs a drawn video', mp4, mode)
    elif mp4.exists() and not upgrade(VD / ('%s_p%d_futures.json' % (short, p)), mode):
        sys.exit('%s exists' % mp4)
    if mode != 'trajectory' and ENDONLY is False:
        sys.exit('missing trajectory pictures (run with "end" for an end-only video)')
    if mode == 'trajectory':
        epic = lambda r, s: tpic(r, p, s, sc, tr)
    else:
        epic = lambda r, s: endpic(r, p, s, sc, tr, C['cam'])
    st = K1.states(sc, p); ya = K1.truth_a6(sc, p, st['objects']); ids = sorted(ya)
    eq = [all(st['futures'][f][o] == y for o, y in ya.items()) for f in range(4)]
    head = ['real video'] + ['our method, future %d\n(weight %d%%)' % (f + 1, round(100 * st['mass_norm'][f])) for f in range(4)]
    qhead = ['real video'] + ['future %d (%d%%)' % (f + 1, round(100 * st['mass_norm'][f])) for f in range(4)]
    qw = ('%', ' = share of our method\'s belief among these four futures.')
    O = Out('%s_p%d_fut' % (short, p), 5)
    slow = lambda f: [(SLOWTXT, GREY)] if C['rep'](f) > 1 else []
    qslow = lambda f: QSLOW if C['rep'](f) > 1 else ''
    for f in look:
        P = D.panel(C['rgb'](f))
        O.put([(h, P) for h in head], [('1. The camera sees the start (frame %d).' % f, (0, 0, 0))] + slow(f), times=C['rep'](f),
              phone_im=phone([(h, C['rgb'](f), []) for h in qhead], fit3([(OWN4, (0, 0, 0)), ('1. The camera sees the start.' + qslow(f), (0, 0, 0)), (QW4, GREY)])))
    for f in range(look[-1] + 1, tr):
        if mode == 'trajectory':
            cols = [('real video\n(hidden from the method)', D.panel(C['rgb'](f)))] + [(head[j + 1], D.panel(Image.open(tpic(r, p, s, sc, f)))) for j, (r, s) in enumerate(src)]
            qc = [('real (hidden)', C['rgb'](f), [])] + [(qhead[j + 1], Image.open(tpic(r, p, s, sc, f)), []) for j, (r, s) in enumerate(src)]
            txt = '2. The camera looks away (frame %d). Four possible futures from our method (scene-memory render, no video model).' % f
        else:
            cols = [('real video\n(hidden from the method)', D.panel(C['rgb'](f)))] + [(head[j + 1], dark2(AWAY_END)) for j in range(4)]
            qc = [('real (hidden)', C['rgb'](f), [])] + [(qhead[j + 1], pdark(['not drawn']), []) for j in range(4)]
            txt = '2. The camera looks away (frame %d). In this video the look-away is not drawn; only the return is.' % f
        O.put(cols, [(txt, (0, 0, 0))] + slow(f), times=C['rep'](f),
              phone_im=phone(qc, fit3([(OWN4, (0, 0, 0)), ('2. The camera looks away.' + qslow(f), (0, 0, 0)), (QW4, GREY)])))
    real_m = [k for k in ids if ya[k]]
    mk = [strip([('really moved: %s' % pinwords(real_m), (0, 0, 0))])]
    for j in range(4):
        mk.append(strip([('moves %s' % pinwords([k for k in ids if st['futures'][j][k]]), (0, 0, 0)),
                         ('the same pins as the real video' if eq[j] else 'not the same pins', GREEN if eq[j] else RED)]))
    good = [j + 1 for j in range(4) if eq[j]]
    verdict = ('Future %s moves the same pins as the real video.' % ' and '.join(map(str, good)) if len(good) == 1 else
               'Futures %s move the same pins as the real video.' % ' and '.join(map(str, good))) if good else \
        'None of the four futures moves the same pins as the real video.'
    JUDGED = 'Judged on the simulated state, not on the picture.'
    bottom = [('3. The camera returns (frame %d). %s%s' % (tr, verdict, ' (green frame)' if good else ''), GREEN if good else RED), (JUDGED, GREY),
              ('Weight = how much of our method\'s belief falls on that future, among these four.', GREY)]
    qc = [('real video', C['rgb'](tr), [('moved: %s' % pinwords(real_m), (0, 0, 0))])]
    for j, (r, s) in enumerate(src):
        qc.append((qhead[j + 1], Image.open(epic(r, s)), [('moves %s' % pinwords([k for k in ids if st['futures'][j][k]]), (0, 0, 0)),
                                                          ('same pins' if eq[j] else 'not the same', GREEN if eq[j] else RED)]))
    ph = phone(qc, fit3([(verdict, GREEN if good else RED), (JUDGED, GREY), (OWN4, (0, 0, 0))]), border={j + 1: (0, 170, 0) for j in range(4) if eq[j]})
    O.put([('real video\n(camera returns)', D.panel(C['rgb'](tr)))] + [(head[j + 1], D.panel(Image.open(epic(r, s)))) for j, (r, s) in enumerate(src)],
          bottom, mk=mk, border={j + 1: (0, 170, 0) for j in range(4) if eq[j]}, times=75, phone_im=ph)
    outs = [mp4, VD / ('%s_p%d_futures_composite_phone.mp4' % (short, p))] + \
        [VD / ('%s_p%d_futures_col%d_%s.mp4' % (short, p, i + 1, n)) for i, n in enumerate(['real', 'future1', 'future2', 'future3', 'future4'])]
    O.encode(outs)
    if PHONEONLY:
        print(outs[1], O.n, 'frames (phone only)', flush=True); return
    json.dump(dict(scene=sc, point=p, method='our method: four futures (SYS-M, decision C29), scene-memory render', npz='sys/belief3/SYSM/p%d/%s_K4.npz' % (p, st['item']),
                   member_ids=st['member_index'], mass_norm=st['mass_norm'], group_mass=st['group_mass'], fill_rule_used=st['fill'],
                   moved_object_ids=[[o for o in st['objects'] if st['futures'][f][o]] for f in range(4)], really_moved=[k for k in ids if ya[k]],
                   equals_true_joint_outcome=eq, any_future_equals_truth=any(eq), on_screen_verdict=verdict, headers=head,
                   truth_scored_set_a6=ya, slow_rule='v2b', slow_factor=4, slowed_frames=C['contact'], gt_contact_frame=C['gt_contact'],
                   video_frames=O.n, fps=30, files=[o.name for o in outs], away_phase=mode, pictures=[str(epic(r, s)) for r, s in src]),
              open(VD / ('%s_p%d_futures.json' % (short, p)), 'w'), indent=1, default=int)
    print(mp4, O.n, 'frames', flush=True)


ENDONLY = False
PHONEONLY = False      # 'phone': re-assemble only the phone composite of a video whose look-away is drawn (DK2 addendum 9 (b))

if __name__ == '__main__':
    a = sys.argv[1:]
    ENDONLY = len(a) > 3 and a[3] == 'end'
    PHONEONLY = len(a) > 3 and a[3] == 'phone'
    {'video': cmd_video, 'futures': cmd_futures}[a[0]](K1.full(a[1]), a[2])
