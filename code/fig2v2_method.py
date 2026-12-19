"""fig2v2_method (card FIGV2, Dec 18): only the three description lines under Imagine, Select, Render changed; writes
fig2_method_v2.pdf/.png. Based on fig2_method: the method in four boxes (Perceive, Imagine, Select, Render) with real input and output crops.

Card FIG-diagrams, 2026-12-18. New file. Rerunnable.
    python fig2_method.py                 -> report2/common/fig2_method.pdf/.png (layout 'row', full width 6.875 in)
    python fig2_method.py --layout col --out DIR   (single-column variant, 3.25 in; kept for comparison only)

Everything shown is read at run time (no number typed in):
- recording: bowling/train/scene_00029 (the teaser's development recording); its fold from devfix/recordings_fold*.txt
- camera, t_turn, t_return: devfix/fold<f>/refs.json ['frames']
- look frames: the 'frames' array of the recording's seen npz (devfix/fold<f>/index.json ['targets']['0'] -> 'seen'); short look (p0)
- number of rollouts: length of the A0 forecast's weight vector (index.json -> 'A0')
- number of futures: the s* folders of devfix/fold<f>/t0/T0_SYSM/p0 (post-fix renders of the method, futures 1..K)
- real look frames: unmasked development camera frames (raw_extracted/dataset/bowling/scene_00029/<camera>/rgb/<frame>.jpg)
- which future matches the real return: report2/common/fig2_teaser.json 'futures_matching_truth' (the read-out of the
  teaser, same recording and the same render files; asserted)
Card FIGFIX-diagrams: tag on the matching future, futures crop from x = 0, Render text rebroken, wider look stack.
Only development data; post-fix pictures only.
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402
from PIL import Image  # noqa: E402

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
DEVFIX = OO + '/devfix'
RAW = B + '/data/gs_physics/raw_extracted/dataset'
OUT = OO + '/report2/common'
SCENE = 'bowling/train/scene_00029'
POINT = 0                                   # short look

OURS = '#483e8c'
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'axes.unicode_minus': True})
FS_BOX, FS_TXT, FS_LAB = 9, 7.5, 8


def data():
    fold = None
    for f in sorted(glob.glob(DEVFIX + '/recordings_fold*.txt')):
        if SCENE in [l.strip() for l in open(f)]:
            fold = int(re.search(r'fold(\d+)', f).group(1))
    assert fold is not None
    fd = '%s/fold%d' % (DEVFIX, fold)
    ref = json.load(open(fd + '/refs.json'))['frames'][SCENE]
    it = json.load(open(fd + '/index.json'))['targets'][str(POINT)][SCENE]
    look = [int(x) for x in np.load(it['seen'])['frames']]
    n_roll = int(np.load(it['A0'])['weight'].shape[0])
    sdirs = sorted(glob.glob('%s/t0/T0_SYSM/p%d/s*' % (fd, POINT)), key=lambda p: int(p.rsplit('s', 1)[1]))
    item = SCENE.replace('/', '__')
    cam = ref['camera']
    fut = ['%s/%s/%s/%05d.png' % (s, item, cam, ref['t_return']) for s in sdirs]
    assert all(os.path.exists(f) for f in fut), fut
    lk = ['%s/%s/%s/rgb/%05d.jpg' % (RAW, SCENE.replace('/train/', '/'), cam, f) for f in look]
    tz = json.load(open(OUT + '/fig2_teaser.json'))
    assert tz['scene'] == SCENE and [os.path.realpath(f) for f in tz['files']['ours']] == [os.path.realpath(f) for f in fut], \
        'teaser json is not about these futures'
    match = [bool(x) for x in tz['futures_matching_truth']]
    return dict(fold=fold, look=look, look_files=lk, fut_files=fut, n_roll=n_roll, K=len(fut), ref=ref, match=match)


# crop boxes in the 640x480 frame (x0, y0, x1, y1): chosen to hold every pin and the ball of the look; the futures' box holds
# the pin group and the lane to its left where pins land
CROP_IN = (190, 160, 390, 290)
CROP_OUT = (0, 150, 345, 315)


def crop(f, box):
    return np.asarray(Image.open(f).convert('RGB').crop(box))


def box(ax, x, y, w, h, text):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.04', fc=OURS, ec='black', lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, color='white', ha='center', va='center', fontsize=FS_BOX)


def arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=0.8, color='black', shrinkA=0, shrinkB=0))


def lines(D):
    return {'Perceive': 'tracks the\ndataset\'s poses\nover the look',
            'Imagine': '{:,} physics\nrollouts'.format(D['n_roll']),
            'Select': 'selector picks\nwhich pins move,\nkeeps up to\n%d futures' % D['K'],
            'Render': 'moves objects in\nthe remembered\nscene (no\nvideo model)'}


def photo_stack(fig, D, x, y, w, unit_w, unit_h):
    """look frames as a small stack, the last frame in front; x, y, w in inches; returns the front image's height."""
    ims = [crop(f, CROP_IN) for f in D['look_files']]
    off = 0.06
    n = len(ims)
    fw = w - (n - 1) * off                                   # width of one frame
    fh = fw * ims[0].shape[0] / ims[0].shape[1]               # height from the crop's own aspect (no stretch)
    h = fh + (n - 1) * off
    for i, im in enumerate(ims):
        dx = (n - 1 - i) * off
        a = fig.add_axes([(x + (n - 1) * off - dx) / unit_w, (y + dx) / unit_h, fw / unit_w, fh / unit_h])
        a.imshow(im, interpolation='lanczos', aspect='auto'); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.6); s.set_color('black')
    return h


def fut_grid(fig, D, x, y, w, unit_w, unit_h, cols):
    ims = [crop(f, CROP_OUT) for f in D['fut_files']]
    g = 0.04
    rows = int(np.ceil(len(ims) / cols))
    tw = (w - (cols - 1) * g) / cols
    th = tw * ims[0].shape[0] / ims[0].shape[1]
    H = rows * th + (rows - 1) * g
    for i, im in enumerate(ims):
        r, c = divmod(i, cols)
        a = fig.add_axes([(x + c * (tw + g)) / unit_w, (y + H - (r + 1) * th - r * g) / unit_h, tw / unit_w, th / unit_h])
        a.imshow(im, interpolation='lanczos', aspect='auto'); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.6); s.set_color('black')
        a.text(0.03, 0.95, str(i + 1), transform=a.transAxes, ha='left', va='top', fontsize=FS_TXT, color='white')
        if D['match'][i]:                             # under the number, on the empty floor left of the pin (this recording)
            a.text(0.025, 0.72, 'matches\nthe real\nreturn', transform=a.transAxes, ha='left', va='top', fontsize=FS_TXT,
                   color='white', linespacing=1.1, bbox=dict(boxstyle='square,pad=0.08', fc='black', ec='none', alpha=0.55))
    return H, tw


def layout_row(D, out):
    W, H = 6.875, 1.40
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    m = 0.01                                          # margin so that the outer photo borders are not clipped
    in_w, out_w, gap = 0.86, 2.26, 0.15
    bw = (W - 2 * m - in_w - out_w - 5 * gap) / 4
    bh = 0.25
    yc = 0.66                                         # centre line of photos and boxes
    # input: stack of look frames, centred on the line
    ims_h = (in_w - 0.12) * (CROP_IN[3] - CROP_IN[1]) / (CROP_IN[2] - CROP_IN[0]) + 0.12
    y_in = yc - ims_h / 2
    ih = photo_stack(fig, D, m, y_in, in_w, W, H)
    ax.text(m + in_w / 2, y_in + ih + 0.03, 'look frames (%d)' % len(D['look']), ha='center', va='bottom', fontsize=FS_LAB)
    x = m + in_w + gap
    arrow(ax, (m + in_w + 0.02, yc), (x, yc))
    descr = []
    for i, (name, txt) in enumerate(lines(D).items()):
        box(ax, x, yc - bh / 2, bw, bh, name)
        descr.append(ax.text(x + bw / 2, yc - bh / 2 - 0.05, txt, ha='center', va='top', fontsize=FS_TXT, linespacing=1.15))
        nx = x + bw + gap
        arrow(ax, (x + bw, yc), (nx - (0.02 if i == 3 else 0), yc))
        x = nx
    tw = (out_w - 0.04) / 2
    gh_est = 2 * tw * (CROP_OUT[3] - CROP_OUT[1]) / (CROP_OUT[2] - CROP_OUT[0]) + 0.04
    gh, _ = fut_grid(fig, D, x, yc - gh_est / 2, out_w - m, W, H, 2)
    ax.text(x + out_w / 2, yc - gh_est / 2 + gh + 0.03, 'futures at the return', ha='center', va='bottom', fontsize=FS_LAB)
    # the lines under neighbouring boxes must not run together (at least 0.06 in apart)
    fig.canvas.draw()
    ext = [t.get_window_extent() for t in descr]
    for e1, e2 in zip(ext, ext[1:]):
        g_in = (e2.x0 - e1.x1) / fig.dpi
        print('gap', round(g_in, 3)); assert g_in >= 0.06, ('descriptions too close', g_in)
    xr = ext[-1].x1 / fig.dpi                         # the last description must stay clear of the futures
    print('clearance to futures (in):', round(x - xr, 3)); assert x - xr >= 0.05, ('Render text runs into the futures', x - xr)
    print('gaps between descriptions (in):', [round((e2.x0 - e1.x1) / fig.dpi, 3) for e1, e2 in zip(ext, ext[1:])])
    save(fig, out)


def layout_col(D, out):
    W, H = 3.25, 2.05
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    gap = 0.12
    bw = (W - 3 * gap) / 4
    bh = 0.32
    yb = 0.62
    xs = [i * (bw + gap) for i in range(4)]
    for i, (name, txt) in enumerate(lines(D).items()):
        box(ax, xs[i], yb, bw, bh, name)
        ax.text(xs[i] + bw / 2, yb - 0.05, txt, ha='center', va='top', fontsize=FS_TXT - 0.5 + 0.5, linespacing=1.1)
        if i < 3:
            arrow(ax, (xs[i] + bw, yb + bh / 2), (xs[i + 1], yb + bh / 2))
    in_w = 1.05
    ih = photo_stack(fig, D, 0, yb + bh + 0.22, in_w, W, H)
    ax.text(in_w / 2, yb + bh + 0.22 + ih + 0.03, 'look frames (%d)' % len(D['look']), ha='center', va='bottom', fontsize=FS_LAB)
    arrow(ax, (xs[0] + bw / 2, yb + bh + 0.2), (xs[0] + bw / 2, yb + bh))
    ow = 1.95
    gh, _ = fut_grid(fig, D, W - ow, yb + bh + 0.22, ow, W, H, 2)
    ax.text(W - ow / 2, yb + bh + 0.22 + gh + 0.03, 'futures at the return', ha='center', va='bottom', fontsize=FS_LAB)
    arrow(ax, (xs[3] + bw / 2, yb + bh), (xs[3] + bw / 2, yb + bh + 0.2))
    save(fig, out)


def save(fig, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + '.pdf', dpi=300)
    fig.savefig(out + '.png', dpi=200)
    plt.close(fig)
    print('wrote', out + '.pdf')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', default='row', choices=['row', 'col'])
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    D = data()
    print('fold', D['fold'], 'look', D['look'], 'return', D['ref']['t_return'], 'rollouts', D['n_roll'], 'futures', D['K'])
    (layout_row if a.layout == 'row' else layout_col)(D, os.path.join(a.out, 'fig2_method_v2'))


if __name__ == '__main__':
    main()
