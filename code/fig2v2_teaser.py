#!/usr/bin/env python
"""fig2v2_teaser (card FIGV2, Dec 18: "at contact" -> "at impact"; "exact" on future 1 -> "matches the real return" if it fits, else "exact match"; outputs *_v2). Based on fig2_teaser (card FIG-photos, Dec 18; revised by card FIGFIX-photos): page-1 strip for one development recording at the short look.
Columns: look frames (seen) | camera away (not seen) | real return | base video model (VACE-1.3B, seed 0) | ours, future 1 |
ours, futures 2 to 4 (small, numbered). A white triangle in every tile marks where a pin that really moved (scorer truth) stood
in the last look frame (the read-out's anchor box). A future whose read-out moves exactly the pins that really moved gets the
tag "exact" (from fig2_photolib.rec fut_match, at run time).
The recording is one of the 24 recordings of the fixed demo-kit rule, picked among them as a clear success of the method
(future 1 moves exactly the pins that really moved). All counts and positions come from files (see fig2_photolib.py).
    PYTHONPATH= $B/env/rfr/bin/python code/fig2_teaser.py [scene_00029]
-> report2/common/fig2_teaser.pdf / .png, and fig2_teaser.json (what was drawn, with the counts)
"""
import json
import sys

import numpy as np

import fig2_photolib as L

SCENE = sys.argv[1] if len(sys.argv) > 1 else 'scene_00029'
KIT = '/global/cfs/cdirs/m4999/rfr_oov2_handoff/export/final/demo_kit'

FULL_W = 6.875          # in, printed width
ASPECT = 1.6            # crop w / h
GAP = 0.04              # in, between tiles of one block
CGAP = 0.08             # in, between columns
AWAY_W = 0.30           # width of the camera-away panel relative to a big tile
TITLE_H = 0.30          # in, room for the column titles
FS = 8                  # pt
RMARGIN = 0.02          # in, keeps the last label inside the page


def tag(ax, text, fs, right=False, bottom=False):
    return ax.text(0.97 if right else 0.03, 0.05 if bottom else 0.95, text, transform=ax.transAxes, ha='right' if right else 'left',
            va='bottom' if bottom else 'top', fontsize=fs, color='black',
            linespacing=1.0, bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='black', lw=0.5))


def fits(fig, ax, tg):
    """True if the tag box lies inside the tile and covers none of the tile's triangle marks."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = tg.get_bbox_patch().get_window_extent(renderer=rend)
    ab = ax.get_window_extent(renderer=rend)
    if bb.x1 > ab.x1 - 1 or bb.x0 < ab.x0 + 1:
        return False
    for ln in ax.lines:
        for px, py in ax.transData.transform(np.c_[ln.get_xdata(), ln.get_ydata()]):
            r = ln.get_markersize() / 72.0 * fig.dpi / 2 + 1
            if bb.x0 - r <= px <= bb.x1 + r and bb.y0 - r <= py <= bb.y1 + r:
                return False
    return True


def tile(fig, x, y, w, h, img, crop, marks, MS=5.0):
    ax = fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H])
    x0, y0, x1, y1 = crop
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation='lanczos')
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    dpp = (y1 - y0) / (h * 72.0)        # image px per printed pt in this tile
    for b in marks:                      # triangle above the pin head, kept inside the tile (clamped, clipped)
        yc = max(b[1] - (0.8 + MS / 2) * dpp, y0 + (MS / 2 + 0.6) * dpp)
        ax.plot([(b[0] + b[2]) / 2], [yc], marker='v', ms=MS, mfc='white', mec='black', mew=0.5, ls='none', clip_on=True)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5); s.set_color('black')
    return ax


def main():
    global FIG_W, FIG_H
    assert ('scene_' + SCENE.split('_')[-1]) in [d for d in __import__('os').listdir(KIT)], 'not a demo-kit recording'
    plt = L.style()
    r = L.rec(SCENE)
    bx = L.pin_boxes(r)
    # crop: every scored pin at the look, plus the real return place of the pins that really moved (read-out masks)
    ids_ret = L.ids_mask(SCENE, r['cam'], r['t_return'])
    allb = dict(bx)
    for k in r['truth_moved']:
        ys, xs = np.nonzero(ids_ret == k)
        if len(xs) > 20:
            allb[('ret', k)] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    crop = L.crop_box(allb, aspect=ASPECT, pad=0.15)
    marks = [bx[k] for k in r['truth_moved'] if k in bx]

    # widths: look block (2 x 2 half tiles) | away | real | base | ours | futures block (2 x 2 half tiles)
    w = (FULL_W - 5 * CGAP - RMARGIN) / (2 + AWAY_W + 3)
    h = w / ASPECT
    hw, hh = (w - GAP) / 2, (h - GAP) / 2
    FIG_W, FIG_H = FULL_W, h + TITLE_H
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    x = 0.0
    titles = []

    # look frames
    pos = [(0, 1), (1, 1), (0, 0)]
    for (cx, cy), f in zip(pos, r['files']['look']):
        tile(fig, x + cx * (hw + GAP), cy * (hh + GAP), hw, hh, L.load(f), crop, marks)
    ax = fig.add_axes([(x + hw + GAP) / FIG_W, 0, hw / FIG_W, hh / FIG_H]); ax.set_axis_off()
    ax.text(0.06, 0.5, '\u2190 last look\nframe, at\nimpact', fontsize=FS - 0.5, va='center', ha='left', linespacing=1.0, transform=ax.transAxes)
    titles.append((x + w / 2, 'Look (%d frames)' % len(r['files']['look'])))
    x += w + CGAP

    # camera away
    aw = AWAY_W * w
    ax = fig.add_axes([x / FIG_W, 0, aw / FIG_W, h / FIG_H])
    ax.set_facecolor('#3a3a3a'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    ax.text(0.5, 0.5, 'impact\nnot\nseen', color='white', fontsize=FS - 0.5, ha='center', va='center', transform=ax.transAxes)
    titles.append((x + aw / 2, 'Camera\naway'))
    x += aw + CGAP

    for j, (f, t) in enumerate(((r['files']['real'], 'Real return'), (r['files']['base'], 'Base video model'),
                                (r['files']['ours'][0], 'Ours, future 1'))):
        ax = tile(fig, x, 0, w, h, L.load(f), crop, marks)
        if j == 2 and r['fut_match'][0]:
            # first placement that stays inside the tile and covers no triangle mark (pins/ball checked by eye on the PNG)
            for lab, right, bottom in (('matches the real return', False, False),
                                       ('exact match', False, False), ('exact match', True, True)):
                tg = tag(ax, lab, FS - 0.5, right, bottom)
                if fits(fig, ax, tg):
                    print('tag on future 1: %r right=%s bottom=%s' % (lab, right, bottom))
                    break
                tg.remove()
            else:
                raise SystemExit('no tag fits without covering a mark')
        titles.append((x + w / 2, t))
        x += w + CGAP

    # futures 2 to 4
    for j, ((cx, cy), f) in enumerate(zip(pos, r['files']['ours'][1:4])):
        ax = tile(fig, x + cx * (hw + GAP), cy * (hh + GAP), hw, hh, L.load(f), crop, marks, MS=4.0)
        tag(ax, '%d exact' % (j + 2) if r['fut_match'][j + 1] else '%d' % (j + 2), FS - 0.5)
    ax = fig.add_axes([(x + hw + GAP) / FIG_W, 0, hw / FIG_W, hh / FIG_H]); ax.set_axis_off()
    ax.plot([0.08], [0.5], marker='v', ms=5.0, mfc='white', mec='black', mew=0.5, ls='none', transform=ax.transAxes)
    lt = ax.text(0.17, 0.5, 'where the\nmoved pin\nstood', fontsize=FS - 0.5, va='center', ha='left', linespacing=1.0,
                 transform=ax.transAxes)
    rend = fig.canvas.get_renderer()
    assert lt.get_window_extent(renderer=rend).x1 <= fig.dpi * FIG_W, ('legend runs off the page', lt.get_window_extent(renderer=rend).x1 / fig.dpi, FIG_W)
    titles.append((x + w / 2, 'Ours, futures 2 to 4'))

    for xc, t in titles:
        fig.text(xc / FIG_W, (h + 0.04) / FIG_H, t, ha='center', va='bottom', fontsize=FS, linespacing=1.0)
    L.save(fig, 'fig2_teaser_v2')
    plt.close(fig)
    info = dict(scene=r['scene'], camera=r['cam'], look_frames=r['look'], t_turn=r['t_turn'], t_return=r['t_return'],
                fold=r['fold'], files=r['files'], crop_xyxy=crop, pins_scored=r['keys'], pins_really_moved=r['truth_moved'],
                counts=r['counts'], futures_matching_truth=r['fut_match'],
                ours_classes=[{str(k): f.get(k) for k in r['keys']} for f in r['fut']],
                base_seed0_classes={str(k): r['base'].get(k) for k in r['keys']},
                tile_in=dict(big_w=round(w, 3), big_h=round(h, 3), small_w=round(hw, 3)),
                pin_px_at_300dpi=dict(big=round(float(np.median([b[2] - b[0] for b in bx.values()])) / (crop[2] - crop[0]) * w * 300, 1),
                                      small=round(float(np.median([b[2] - b[0] for b in bx.values()])) / (crop[2] - crop[0]) * hw * 300, 1)))
    json.dump(info, open(L.OUT + '/fig2_teaser_v2.json', 'w'), indent=1)
    print(json.dumps({k: info[k] for k in ('scene', 'counts', 'futures_matching_truth', 'crop_xyxy', 'tile_in', 'pin_px_at_300dpi')}))


if __name__ == '__main__':
    main()
