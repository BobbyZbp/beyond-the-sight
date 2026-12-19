"""Shared loaders for fig2_teaser.py and fig2_grid.py (card FIG-photos, Dec 18). Development recordings only, short look (+0).

Every count and every pin position is read at run time from files on disk:
  truth (pin really moved)   devfix/oo/T2/scores/pins_p0.json, method FROZEN, outcome (the scorer's truth, results_r123.py)
  ours, future 1 read-out    devfix/oo/T3r4/T0_SYS_p0.json per_sample[0] (post-fix METHOD row of tables/postfix)
  ours, futures 2-4 read-out devfix/fold*/read/T0_SYSM_p0.json per_sample[1..3]
  base video model read-out  devfix/oo/T3r4/BASE_p0.json per_sample[0] (seed 0)
  camera, t_turn, t_return   T3/readout_real.json frames;  look frames: the seen npz of devfix/fold*/index.json targets['0']
  pin positions              the read-out's anchor mask: DAM4SAM segmentation of the camera at t_turn, coloured by the
                             objects' colour keys (sm.Cam with RFR_INPUT_FIXES=0, replicated here without gs_cache)
Pictures: real frames raw_extracted/dataset/bowling/<scene>/<cam>/rgb/<frame>.jpg (development scenes only);
ours devfix/fold*/t0/T0_SYSM/p0/s<j>/<item>/<cam>/<t_return>.png (post-fix); base video jobs/run_video/clips/p0/<item>/seed0/
readout_frame.png (the clip frame at the return time that the read-out scored, mapped to the 640x480 camera canvas).
"""
import json
import os

import numpy as np
from PIL import Image

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
DF = OO + '/devfix'
RAW = B + '/data/gs_physics/raw_extracted/dataset'
CONV = B + '/data/gs_physics/converted'
OUT = OO + '/report2/common'
DEV_LIST = B + '/data/train126_ids.txt'

C_OURS, C_BLUE, C_ORANGE = '#483e8c', '#1b76d2', '#dc8969'

_J = {}


def jl(f):
    if f not in _J:
        _J[f] = json.load(open(f))
    return _J[f]


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'mathtext.fontset': 'dejavusans',
                         'pdf.fonttype': 42, 'axes.linewidth': 0.5, 'savefig.dpi': 300})
    return plt


def dev_ids():
    return [l.strip() for l in open(DEV_LIST) if l.strip()]


def fold_of(sc):
    for f in range(5):
        t = jl('%s/fold%d/index.json' % (DF, f))['targets']['0']
        if sc in t:
            return f, t[sc]
    return None, None


def rec(short):
    """short = 'scene_00029' -> dict with all paths and per-pin data for the short look"""
    sc = 'bowling/train/' + short
    item = 'bowling__train__' + short
    fr = jl(OO + '/T3/readout_real.json')['frames'][sc]
    cam, tt, tr = fr['camera'], int(fr['t_turn']), int(fr['t_return'])
    fold, tg = fold_of(sc)
    look = [int(x) for x in np.load(tg['seen'])['frames']] if tg else [tt]
    truth = {int(o['object']): int(o['outcome']) for o in jl(DF + '/oo/T2/scores/pins_p0.json')['pins']
             if o['method'] == 'FROZEN' and o['scene'] == sc}

    def per(f, j):
        d = jl(f)
        return {int(k.rsplit('|', 1)[1]): v[j] for k, v in d['per_sample'].items() if k.rsplit('|', 1)[0] == sc and len(v) > j}
    m1 = per(DF + '/oo/T3r4/T0_SYS_p0.json', 0)
    real_cls = {int(k.rsplit('|', 1)[1]): v for k, v in jl(DF + '/oo/T3r4/T0_SYS_p0.json')['real'].items()
                if k.rsplit('|', 1)[0] == sc}
    fut = [m1] + ([per('%s/fold%d/read/T0_SYSM_p0.json' % (DF, fold), j) for j in (1, 2, 3)] if fold is not None else [])
    if fold is not None:   # future 1 of the fold read file (picture s0, test_pipeline.py read: sample n -> folder s<n>) = METHOD row
        f0 = per('%s/fold%d/read/T0_SYSM_p0.json' % (DF, fold), 0)
        assert all(f0.get(k) == v for k, v in m1.items()), ('fold read sample 0 differs from T0_SYS sample 0', sc)
    base = per(DF + '/oo/T3r4/BASE_p0.json', 0)
    keys = sorted(set(truth) & set(m1) & set(real_cls))          # the scorer's object set for the METHOD row
    files = dict(
        look=['%s/bowling/%s/%s/rgb/%05d.jpg' % (RAW, short, cam, f) for f in look],
        real='%s/bowling/%s/%s/rgb/%05d.jpg' % (RAW, short, cam, tr),
        base='%s/jobs/run_video/clips/p0/%s/seed0/readout_frame.png' % (OO, item),
        ours=['%s/fold%d/t0/T0_SYSM/p0/s%d/%s/%s/%05d.png' % (DF, fold, j, item, cam, tr) for j in range(4)] if fold is not None else [])
    moved = lambda c: c is not None and c != 'STAYED'
    tm = [k for k in keys if truth[k] == 1]
    tr_ = [k for k in keys if truth[k] == 0]
    # hit rule of the scorer (score_video4.py, C26a i): MOVED, or GONE_ALTERED where the real frame reads GONE_ALTERED
    hit = lambda c, k: c == 'MOVED' or (c == 'GONE_ALTERED' and real_cls.get(k) == 'GONE_ALTERED')
    cnt = dict(n=len(keys), true_moved=len(tm),
               ours_hit=sum(hit(m1.get(k), k) for k in tm), ours_fa=sum(moved(m1.get(k)) for k in tr_),
               base_hit=sum(hit(base.get(k), k) for k in tm if k in base), base_fa=sum(moved(base.get(k)) for k in tr_ if k in base),
               base_n=sum(k in base for k in keys))
    fut_match = []
    for f in fut:
        fut_match.append(all(k in f for k in keys) and all(moved(f[k]) == bool(truth[k]) for k in keys))
    return dict(scene=sc, short=short, item=item, cam=cam, t_turn=tt, t_return=tr, look=look, fold=fold, files=files,
                keys=keys, truth_moved=tm, counts=cnt, fut_match=fut_match, fut=fut, base=base)


def ids_mask(short, cam, frame):
    meta = jl('%s/bowling/train/%s.json' % (CONV, short))
    seg = np.array(Image.open('%s/bowling/%s/%s/filtered_segmentation_DAM4SAM/%05d.png' % (RAW, short, cam, frame)))[..., :3].astype(int)
    ids = np.zeros(seg.shape[:2], np.int16)
    for o in meta['objects']:
        col = np.round(np.array([float(x) for x in o['colour_key'].split('_')]) * 255).astype(int)
        ids[np.abs(seg - col).sum(-1) <= 3] = o['id']
    return ids


def pin_boxes(r):
    """{pin: (x0, y0, x1, y1)} of the read-out's anchor mask (camera at t_turn) for the scored pins"""
    ids = ids_mask(r['short'], r['cam'], r['t_turn'])
    out = {}
    for k in r['keys']:
        ys, xs = np.nonzero(ids == k)
        if len(xs):
            out[k] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return out


def crop_box(boxes, W=640, H=480, aspect=1.0, pad=0.30, minw=150):
    """crop around all scored pins, aspect = w / h, padded; clipped to the image"""
    b = np.array(list(boxes.values()))
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    w, h = (x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad)
    w = max(w, minw)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    w, h = min(w, W), min(h, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0 = int(round(min(max(cx - w / 2, 0), W - w))); Y0 = int(round(min(max(cy - h / 2, 0), H - h)))
    return X0, Y0, X0 + int(round(w)), Y0 + int(round(h))


def load(path, box=None):
    im = np.array(Image.open(path).convert('RGB'))
    if box is not None:
        x0, y0, x1, y1 = box
        im = im[y0:y1, x0:x1]
    return im


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    meta = {'Creator': None, 'Producer': None, 'CreationDate': None}
    fig.savefig('%s/%s.pdf' % (OUT, name), metadata=meta, dpi=300)
    fig.savefig('%s/%s.png' % (OUT, name), dpi=200)


def mark(ax, box, crop, ms=5.0):
    """small white triangle pointing down at the head of a pin that really moved (place: read-out anchor box)"""
    x0, y0, x1, y1 = box
    off = 0.07 * (crop[3] - crop[1])
    ax.plot([(x0 + x1) / 2], [max(y0 - off, crop[1] + 0.05 * (crop[3] - crop[1]))], marker='v', ms=ms, mfc='white', mec='black',
            mew=0.5, ls='none', clip_on=False)
