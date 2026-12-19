#!/usr/bin/env python
"""fig3_teaser (card FIG3-TEASER, Dec 18; spec STORY_1218.md ADDENDUM 5, "F1 teaser").
Redraw of fig2v2_teaser.py (left untouched) on the same recording, post-fix pictures only, loaders of fig2_photolib.py unchanged.
Two rows of five equal frames, one crop for all ten:
 (a) What the camera sees, and what happened: look frame 1 | look frame 2 | look frame 3 (impact) | camera away | real return
 (b) Predictions of the return: base video model (VACE-1.3B, seed 0) | ours, futures 1 to 4
Mark: white down-triangle with thin black edge above the place (read-out anchor box, camera at t_turn) where each pin that really
moved (scorer truth) stood; the same in every photo, explained once in the header of row (b).
Tag "exact match": future j whose read-out moves exactly the scored pins that really moved = fig2_photolib.rec()['fut_match'][j]
(the rule fig2v2_teaser.py uses for future 1), applied to all four futures.
    PYTHONPATH= $B/env/rfr/bin/python code/fig3_teaser.py [scene_00029]
-> report2/common/fig3_teaser.pdf / .png / .json
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig2_photolib as L
import fig3_style as S

SCENE = sys.argv[1] if len(sys.argv) > 1 else 'scene_00029'
KIT = '/global/cfs/cdirs/m4999/rfr_oov2_handoff/export/final/demo_kit'
STEM = L.OUT + '/fig3_teaser'

FIG_W, FIG_H = S.W_DOUBLE, 2.04   # printed box 6.875 x 2.05 (G8); 0.01 under so the PDF box never exceeds 2.05
HGAP = 0.05        # in, between frames of a row
HDR = 0.165        # in, row header line: "(a) title"
LAB = 0.135        # in, frame label line
RGAP = 0.03        # in, between row (a) and the header of row (b)
BOT = 0.01         # in, bottom margin
MX = 0.012         # in, left and right inset so the outer borders and labels are not clipped
PIN_BOXES = []     # anchor boxes of the scored pins, set in main(); the tag may cover none of them
MS = 5.0           # pt, triangle mark


def fx(x):
    return x / FIG_W


def fy(y_from_top):
    return 1 - y_from_top / FIG_H


def mark_at(ax, b, crop, h):
    """white down-triangle above the pin head (anchor box b), kept inside the frame; same as fig2v2_teaser.tile"""
    x0, y0, x1, y1 = crop
    dpp = (y1 - y0) / (h * 72.0)
    yc = max(b[1] - (0.8 + MS / 2) * dpp, y0 + (MS / 2 + 0.6) * dpp)
    ax.plot([(b[0] + b[2]) / 2], [yc], marker='v', ms=MS, mfc='white', mec='black', mew=0.5, ls='none', clip_on=True)


def photo(fig, x, ytop, w, h, img, crop, marks):
    ax = fig.add_axes([fx(x), fy(ytop + h), fx(w), h / FIG_H])
    x0, y0, x1, y1 = crop
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation='lanczos')
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    for b in marks:
        mark_at(ax, b, crop, h)
    S.frame_border(ax)
    return ax


def tag(ax, text, right, bottom):
    return ax.text(0.97 if right else 0.03, 0.06 if bottom else 0.94, text, transform=ax.transAxes,
                   ha='right' if right else 'left', va='bottom' if bottom else 'top', fontsize=S.FS_MIN, color='black',
                   bbox=dict(boxstyle='square,pad=0.18', fc='white', ec='black', lw=S.LW_FRAME))


def fits(fig, ax, tg):
    """True if the tag box lies inside the frame and covers no triangle mark (as fig2v2_teaser.fits)"""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = tg.get_bbox_patch().get_window_extent(renderer=rend)
    ab = ax.get_window_extent(renderer=rend)
    if bb.x1 > ab.x1 - 1 or bb.x0 < ab.x0 + 1 or bb.y0 < ab.y0 + 1 or bb.y1 > ab.y1 - 1:
        return False
    for ln in ax.lines:
        for px, py in ax.transData.transform(np.c_[ln.get_xdata(), ln.get_ydata()]):
            r = ln.get_markersize() / 72.0 * fig.dpi / 2 + 1
            if bb.x0 - r <= px <= bb.x1 + r and bb.y0 - r <= py <= bb.y1 + r:
                return False
    for b in PIN_BOXES:                  # nor any scored pin (read-out anchor box, camera at t_turn)
        (px0, py0), (px1, py1) = ax.transData.transform([(b[0], b[3]), (b[2], b[1])])
        if px0 < bb.x1 and px1 > bb.x0 and py0 < bb.y1 and py1 > bb.y0:
            return False
    return True


CW, CH = 0.072, 0.062   # in, check mark width and height (about a lower-case letter at 8 pt)
CHECK_LEGEND = 'exact match'


def check(fig, x, ybase):
    """vector check mark, two straight black strokes, left end at x (in), sitting on the baseline ybase (in from top)"""
    xs_ = [x, x + 0.36 * CW, x + CW]
    ys_ = [ybase - 0.45 * CH, ybase, ybase - CH]
    fig.add_artist(plt.Line2D([fx(v) for v in xs_], [fy(v) for v in ys_], color='black', lw=1.0, solid_joinstyle='miter',
                              solid_capstyle='butt', transform=fig.transFigure))


def label(fig, x, ytop, text, colour=None):
    """frame label, left-aligned on the frame; methods carry a small square in their colour"""
    yb = ytop + LAB - 0.035   # baseline-ish (va='baseline')
    if colour is not None:
        q = 0.075
        fig.add_artist(Rectangle((fx(x), fy(yb - 0.005)), q / FIG_W, q / FIG_H, transform=fig.transFigure,
                                 fc=colour, ec='black', lw=0.4))
        x += q + 0.04
    return fig.text(fx(x), fy(yb), text, ha='left', va='baseline', fontsize=S.FS)


def main():
    assert SCENE in os.listdir(KIT), 'not a demo-kit recording'
    S.apply()
    r = L.rec(SCENE)
    bx = L.pin_boxes(r)
    assert len(r['files']['look']) == 3 and len(r['files']['ours']) == 4

    global PIN_BOXES
    PIN_BOXES = list(bx.values())
    w = (FIG_W - 2 * MX - 4 * HGAP) / 5
    h = (FIG_H - BOT - RGAP - 2 * (HDR + LAB)) / 2
    aspect = w / h
    # crop as fig2v2_teaser (scored pins at the look + real return place of the really moved pins), at this frame aspect
    ids_ret = L.ids_mask(SCENE, r['cam'], r['t_return'])
    allb = dict(bx)
    for k in r['truth_moved']:
        ys, xs = np.nonzero(ids_ret == k)
        if len(xs) > 20:
            allb[('ret', k)] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    crop = L.crop_box(allb, aspect=aspect, pad=0.15)
    marks = [bx[k] for k in r['truth_moved'] if k in bx]

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    xs = [MX + j * (w + HGAP) for j in range(5)]
    ya = HDR + LAB                       # top of row (a) frames
    yb_hdr = ya + h + RGAP               # top of row (b) header
    yb = yb_hdr + HDR + LAB              # top of row (b) frames

    def header(ytop, panel, title):
        t = S.panel_label(fig, panel, fx(MX), fy(ytop + HDR - 0.03), va='baseline', transform=fig.transFigure)
        fig.text(fx(MX + 0.25), fy(ytop + HDR - 0.03), title, ha='left', va='baseline', fontsize=S.FS)
        return t

    # ---- row (a) ----
    header(0.0, '(a)', 'What the camera sees, and what happened')
    look_lab = ['Look frame 1', 'Look frame 2', 'Look frame 3: impact']
    for j, f in enumerate(r['files']['look']):
        label(fig, xs[j], HDR, look_lab[j])
        photo(fig, xs[j], ya, w, h, L.load(f), crop, marks)
    ax = fig.add_axes([fx(xs[3]), fy(ya + h), fx(w), h / FIG_H])
    ax.set_facecolor(S.C_AWAY)
    S.frame_border(ax)
    ax.text(0.5, 0.5, 'camera away:\noutcome not seen', color='white', fontsize=S.FS, ha='center', va='center',
            linespacing=1.15, transform=ax.transAxes)
    # no label above the dark block: its own text says it (no repetition)
    label(fig, xs[4], HDR, 'Real return')
    photo(fig, xs[4], ya, w, h, L.load(r['files']['real']), crop, marks)

    # ---- row (b) ----
    header(yb_hdr, '(b)', 'Predictions of the return')
    # key for the mark, once, right end of the row (a) header (where the mark is first met)
    yk = HDR - 0.03
    kt = fig.text(fx(FIG_W - MX), fy(yk), 'where the pin that really moved stood', ha='right', va='baseline', fontsize=S.FS)
    fig.canvas.draw()
    kb = kt.get_window_extent(renderer=fig.canvas.get_renderer())
    fig.add_artist(plt.Line2D([(kb.x0 / fig.dpi - 0.08) / FIG_W], [fy(yk - 0.035)], marker='v', ms=MS, mfc='white', mec='black',
                              mew=0.5, ls='none', transform=fig.transFigure))
    preds = [(r['files']['base'], 'Base video model', S.C_VIDEO, None)] + \
            [(r['files']['ours'][j], 'Ours, future %d' % (j + 1), S.C_OURS, j) for j in range(4)]
    tags = {}
    for j, (f, t, c, fj) in enumerate(preds):
        lt = label(fig, xs[j], yb_hdr + HDR, t, c)
        photo(fig, xs[j], yb, w, h, L.load(f), crop, marks)
        if fj is not None and r['fut_match'][fj]:
            # check mark right after the label (vector, two strokes), explained once in the row (b) header
            fig.canvas.draw()
            x0 = lt.get_window_extent(renderer=fig.canvas.get_renderer()).x1 / fig.dpi + 0.04
            check(fig, x0, yb_hdr + HDR + LAB - 0.035)
            tags[fj + 1] = dict(mark='check mark (vector, two strokes, 1 pt) after the label', x_in=round(x0, 3))

    # legend of the check mark, right end of the row (b) header (as the row (a) key)
    ykb = yb_hdr + HDR - 0.03
    ct = fig.text(fx(FIG_W - MX), fy(ykb), CHECK_LEGEND, ha='right', va='baseline', fontsize=S.FS)
    fig.canvas.draw()
    check(fig, ct.get_window_extent(renderer=fig.canvas.get_renderer()).x0 / fig.dpi - 0.04 - CW, ykb)

    S.save(fig, STEM)
    plt.close(fig)

    src_f1 = L.DF + '/oo/T3r4/T0_SYS_p0.json per_sample[0]'
    src_f = '%s/fold%d/read/T0_SYSM_p0.json per_sample[%%d]' % (L.DF, r['fold'])
    info = dict(
        scene=r['scene'], camera=r['cam'], look_frames=r['look'], t_turn=r['t_turn'], t_return=r['t_return'], fold=r['fold'],
        files=r['files'], crop_xyxy=list(crop), frame_in=dict(w=round(w, 4), h=round(h, 4)), printed_in=[FIG_W, FIG_H],
        pins_scored=r['keys'], pins_really_moved=r['truth_moved'],
        mark_boxes_t_turn={str(k): bx[k] for k in r['truth_moved'] if k in bx},
        exact_match=dict(
            rule='read-out of the future moves (class != STAYED) exactly the scored pins whose scorer truth is 1; '
                 'fig2_photolib.rec fut_match (same rule as fig2v2_teaser.py for future 1)',
            per_future={str(j + 1): bool(m) for j, m in enumerate(r['fut_match'])},
            mark_per_future={str(k): v for k, v in tags.items()}, legend=dict(mark='check mark', text=CHECK_LEGEND, place='right end of the row (b) header'),
            sources=dict(truth=L.DF + '/oo/T2/scores/pins_p0.json pins[method=FROZEN, scene].outcome',
                         future_1=src_f1, futures_2_4=[src_f % j for j in (1, 2, 3)])),
        ours_classes=[{str(k): f.get(k) for k in r['keys']} for f in r['fut']],
        base_seed0_classes={str(k): r['base'].get(k) for k in r['keys']},
        counts=r['counts'])
    json.dump(info, open(STEM + '.json', 'w'), indent=1)
    print(json.dumps({k: info[k] for k in ('scene', 'crop_xyxy', 'frame_in', 'pins_really_moved', 'counts')}))
    print('exact match:', info['exact_match']['per_future'], 'placement:', tags)


if __name__ == '__main__':
    main()
