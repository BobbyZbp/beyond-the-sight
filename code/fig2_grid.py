#!/usr/bin/env python
"""fig2_grid (card FIG-photos, Dec 18; revised by card FIGFIX-photos): qualitative grid, short look, development recordings.
Two groups of recordings, labelled on the figure:
  (a) by rule: positions 10, 31, 52, 73, 94, 115 (1-based) of the sorted development list (data/train126_ids.txt), shown
      whatever they look like. A recording that lacks a file is replaced by the next position (logged in fig2_grid.json).
  (b) failure cases: by default the four named in the demo kit (E/final/demo_kit/failure_cases.json, written Dec 12, i.e.
      picked by the kit's rule on the read-out BEFORE the Dec 13 fix; the pictures here are post-fix). With the argument
      `postfix` the kit's rule is applied again to the post-fix read-out instead (lowest share of pins right for future 1 over
      the 24 kit recordings; ties broken by the order of the sorted list).
Per recording four pictures: last look frame | real return | base video model (VACE-1.3B, seed 0, the clip frame at the return
that the read-out scored) | ours (future 1, post-fix render). Pins that really moved (scorer truth) are outlined in white in
the last look frame only, one outline per pin, traced from the read-out's anchor mask (DAM4SAM segmentation at t_turn, which is
the last look frame). Under each recording: counts from the read-out files (fig2_photolib.py).
    PYTHONPATH= $B/env/rfr/bin/python code/fig2_grid.py [kit|postfix]  -> report2/common/fig2_grid.pdf / .png / .json
"""
import json
import os
import sys

import numpy as np
import fig2_photolib as L

POSITIONS = (10, 31, 52, 73, 94, 115)
KIT = '/global/cfs/cdirs/m4999/rfr_oov2_handoff/export/final/demo_kit'
FAILSET = sys.argv[1] if len(sys.argv) > 1 else 'kit'
FULL_W = 6.875
ASPECT = 1.5
GAP = 0.03            # in, between tiles
BGAP = 0.17           # in, between the two recordings of a row
TITLE_H = 0.25        # in, two-line column titles
GLAB_H = 0.17         # in, one group label line
TEXT_H = 0.255        # in, two text lines under a block
RGAP = 0.035
GSEP = 0.06            # in, extra space above the second group label
FS = 8
FS_S = 7.5
OUT_LW = 0.8          # pt, outline of a pin that really moved
COLS = ('Last look\nframe', 'Real return', 'Base video\nmodel', 'Ours,\nfuture 1')


def has_files(r):
    f = r['files']
    return r['fold'] is not None and all(os.path.exists(p) for p in [f['look'][-1], f['real'], f['base'], f['ours'][0]])


def pick_rule(ids):
    log, out, taken = [], [], set()
    for p in POSITIONS:
        q = p
        while True:
            r = L.rec(ids[q - 1])
            if ids[q - 1] not in taken and has_files(r):
                break
            log.append('position %d (%s) lacks a file; next position' % (q, ids[q - 1]))
            q += 1
        taken.add(ids[q - 1])
        out.append((p, q, r))
    return out, log


def share_right(r):
    """the kit's failure rule on the read-out of future 1: share of scored pins where moved (class != STAYED) == truth"""
    f = r['fut'][0]
    ok = [(f.get(k) is not None and f[k] != 'STAYED') == (k in r['truth_moved']) for k in r['keys']]
    return sum(ok) / len(ok)


def pick_fail(ids):
    kit = sorted(d for d in os.listdir(KIT) if d.startswith('scene_'))
    shares = {s: share_right(L.rec(s)) for s in kit}
    if FAILSET == 'kit':
        names = json.load(open(KIT + '/failure_cases.json'))['failure_cases']
    else:
        names = sorted(kit, key=lambda s: (shares[s], ids.index(s)))[:4]
    out = []
    for s in names:
        assert s in ids, ('not a development recording', s)
        r = L.rec(s)
        assert has_files(r), ('missing file', s)
        out.append((None, None, r))
    return out, {s: round(v, 3) for s, v in sorted(shares.items(), key=lambda t: (t[1], ids.index(t[0])))}


def outline(ax, ids, k, crop):
    """white outline of pin k in the last look frame (read-out anchor mask), vector contour, kept inside the tile"""
    X0, Y0, X1, Y1 = crop
    m = (ids[Y0:Y1, X0:X1] == k).astype(float)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    ax.contour(xx + 0.5, yy + 0.5, m, levels=[0.5], colors='white', linewidths=OUT_LW)


def fits(fig, t, width_in, what):
    r = fig.canvas.get_renderer()
    w = t.get_window_extent(renderer=r).width / fig.dpi
    assert w <= width_in + 1e-3, ('text too wide', what, round(w, 3), round(width_in, 3))
    return round(w, 3)


def main():
    plt = L.style()
    ids = L.dev_ids()
    assert ids == sorted(ids)
    rule, log = pick_rule(ids)
    fail, kit_shares = pick_fail(ids)
    groups = [('rule', 'Picked by rule: positions %s of the sorted development list' % ', '.join(str(p) for p in POSITIONS), rule),
              ('fail', ('Failure cases' if FAILSET == 'kit'
                        else 'Failure cases (fewest pins right)'), fail)]
    bw = (FULL_W - BGAP) / 2
    w = (bw - 3 * GAP) / 4
    h = w / ASPECT
    rowh = h + TEXT_H
    nrows = sum((len(g[2]) + 1) // 2 for g in groups)
    FIG_H = TITLE_H + len(groups) * GLAB_H + (len(groups) - 1) * GSEP + nrows * rowh + (nrows - len(groups)) * RGAP
    fig = plt.figure(figsize=(FULL_W, FIG_H))
    widths = {}
    # column titles
    for blk in range(2):
        for c in range(4):
            xc = blk * (bw + BGAP) + c * (w + GAP) + w / 2
            t = fig.text(xc / FULL_W, (FIG_H - TITLE_H + 0.02) / FIG_H, COLS[c], ha='center', va='bottom', fontsize=FS, linespacing=1.0)
            widths['title %d %d' % (blk, c)] = fits(fig, t, w, COLS[c])
    info, totals = [], {}
    ytop = FIG_H - TITLE_H
    for gi, (gname, glab, picks) in enumerate(groups):
        ytop -= GSEP if gi else 0.0
        ty = ytop - GLAB_H + 0.035
        t = fig.text(0, ty / FIG_H, glab, ha='left', va='bottom', fontsize=FS)
        widths['group ' + gname] = fits(fig, t, FULL_W * 0.70, glab)
        if gname == 'rule':   # key for the outline, right end of the first group label
            kt = fig.text(1.0, ty / FIG_H, 'Outlined in the last look frame: pins that really moved', ha='right', va='bottom', fontsize=FS)
            kw = fits(fig, kt, FULL_W, 'key')
            assert FULL_W - kw - 0.15 > widths['group rule'], 'key runs into the group label'
        ytop -= GLAB_H
        tot = dict(recordings=[], true_moved=0, ours_hit=0, ours_fa=0, resting=0, base_hit=0, base_fa=0,
                   future1_exact=[], any_of_4_exact=[])
        for i, (pos, used, r) in enumerate(picks):
            row, blk = i // 2, i % 2
            x0 = blk * (bw + BGAP)
            yt = ytop - row * (rowh + RGAP)
            y = yt - h
            bx = L.pin_boxes(r)
            moved = [k for k in r['truth_moved'] if k in bx]
            crop = L.crop_box(bx, aspect=ASPECT, pad=0.16)
            ids_look = L.ids_mask(r['short'], r['cam'], r['t_turn'])
            assert r['files']['look'][-1].endswith('/%05d.jpg' % r['t_turn']), 'mask frame is not the last look frame'
            f = r['files']
            for c, p in enumerate((f['look'][-1], f['real'], f['base'], f['ours'][0])):
                ax = fig.add_axes([(x0 + c * (w + GAP)) / FULL_W, y / FIG_H, w / FULL_W, h / FIG_H])
                X0, Y0, X1, Y1 = crop
                ax.imshow(L.load(p)[Y0:Y1, X0:X1], extent=(X0, X1, Y1, Y0), interpolation='lanczos')
                ax.set_xlim(X0, X1); ax.set_ylim(Y1, Y0)
                if c == 0:
                    for k in moved:
                        outline(ax, ids_look, k, crop)
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_linewidth(0.5)
            n = r['counts']
            nm, nr = n['true_moved'], n['n'] - n['true_moved']
            l1 = 'Recording %s: %d of %d pins really moved.' % (r['short'].split('_')[-1], nm, n['n'])
            l2 = 'Ours moves %d of %d and %d of %d resting; base video model %d and %d.' % (
                n['ours_hit'], nm, n['ours_fa'], nr, n['base_hit'], n['base_fa'])
            t = fig.text(x0 / FULL_W, (y - 0.03) / FIG_H, l1 + '\n' + l2, ha='left', va='top', fontsize=FS_S, linespacing=1.15)
            widths['sub ' + r['short']] = fits(fig, t, bw - 0.12, r['short'])
            pw = float(np.median([b[2] - b[0] for b in bx.values()]))
            sid = r['short'].split('_')[-1]
            tot['recordings'].append(sid)
            for a in ('true_moved', 'ours_hit', 'ours_fa', 'base_hit', 'base_fa'):
                tot[a] += n[a]
            tot['resting'] += nr
            if r['fut_match'] and r['fut_match'][0]:
                tot['future1_exact'].append(sid)
            if any(r['fut_match']):
                tot['any_of_4_exact'].append(sid)
            info.append(dict(group=gname, position=pos, position_used=used, scene=r['scene'], camera=r['cam'], look_frames=r['look'],
                             t_return=r['t_return'], fold=r['fold'], files=dict(look_last=f['look'][-1], real=f['real'], base=f['base'],
                             ours=f['ours'][0]), crop_xyxy=crop, pins_scored=r['keys'], pins_really_moved=r['truth_moved'],
                             counts=n, ours_future1_matches=r['fut_match'][0] if r['fut_match'] else None,
                             ours_any_of_4_matches=any(r['fut_match']), share_pins_right_future1=round(share_right(r), 3),
                             ours_classes={str(k): r['fut'][0].get(k) for k in r['keys']},
                             base_seed0_classes={str(k): r['base'].get(k) for k in r['keys']},
                             pin_px_at_300dpi=round(pw / (crop[2] - crop[0]) * w * 300, 1)))
        totals[gname] = tot
        ytop -= ((len(picks) + 1) // 2) * (rowh + RGAP) - RGAP
    L.save(fig, 'fig2_grid')
    plt.close(fig)
    json.dump(dict(rule='group rule: positions %s of the sorted development list, short look' % (POSITIONS,), replacements=log,
                   failure_set=FAILSET, failure_source=(KIT + '/failure_cases.json') if FAILSET == 'kit' else 'kit rule on post-fix read-out',
                   kit_share_pins_right_postfix=kit_shares, caption_totals=totals,
                   fig_in=dict(w=FULL_W, h=round(FIG_H, 3)), tile_in=dict(w=round(w, 3), h=round(h, 3)), text_width_in=widths,
                   rows=info), open(L.OUT + '/fig2_grid.json', 'w'), indent=1)
    for d in info:
        print(d['group'], d['scene'], d['counts'], 'f1', d['ours_future1_matches'], 'any4', d['ours_any_of_4_matches'],
              'crop', d['crop_xyxy'], 'pin px', d['pin_px_at_300dpi'])
    print('totals', json.dumps(totals))
    print('fig h', round(FIG_H, 3), 'replacements', log)


if __name__ == '__main__':
    main()
