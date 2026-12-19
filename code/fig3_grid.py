#!/usr/bin/env python
"""fig3_grid (card FIG3-GRID, Dec 18; STORY_1218.md ADDENDUM 5 "F5 grid"; decision.md C84 item 1).

Five development recordings at the short look, post-fix pictures only:
  rule rows    positions 10, 52, 94 (1-based) of the sorted development list (every second of the six positions of fig2_grid.py,
               verified by V47); a recording that lacks a file is replaced by the next position (logged in the json).
  failure rows the first two of fig2_grid.py's post-fix failure rule: among the 24 demo-kit recordings, the lowest share of
               pins whose future-1 call (moved or not moved) equals the truth; ties broken by the order of the sorted list.
Columns: last look frame (pins that really moved outlined in white) | real return | base video model | ours, future 1 | a
per-pin strip: one circle per scored pin, ordered left to right by the centre of the pin in the last look frame (read-out
anchor mask), three rows: really moved (black filled = moved), ours (filled in our colour = future 1 calls it moved, i.e.
class != STAYED), base video model (filled in the video colour, seed 0). Counts below the strip are fig2_photolib.rec counts.
Truth, calls and counts come from fig2_photolib.py unchanged.
    PYTHONPATH= $B/env/rfr/bin/python code/fig3_grid.py  -> report2/common/fig3_grid.pdf / .png / .json
"""
import json
import os

import numpy as np
from matplotlib.patches import Rectangle

import fig2_photolib as L
import fig3_style as S

POS_ALL = (10, 31, 52, 73, 94, 115)     # verified rule of fig2_grid (V47)
POSITIONS = POS_ALL[::2]                # decision C84 item 1: every second -> 10, 52, 94
N_FAIL = 2
EXPECTED = ['00016', '00113', '00227', '00280', '00159']
KIT = '/global/cfs/cdirs/m4999/rfr_oov2_handoff/export/final/demo_kit'

W = S.W_DOUBLE
TW = 1.20             # in, frame width
ASPECT = 1.6
TH = TW / ASPECT
GAP = 0.04            # in, between frames
SGAP = 0.10           # in, before the strip
HEAD = 0.20           # in, column headers
GLAB = 0.20           # in, group label line
RGAP = 0.05           # in, between rows of one group
GSEP = 0.07           # in, between the two groups
PADB = 0.05           # in, background block padding below the last failure row
OUT_LW = 0.8          # pt, outline of a pin that really moved
CIRC_MS = 5.2         # pt, circle diameter in the strip
CIRC_EW = 0.6
COLS = ('Last look frame', 'Real return', 'Base video model', 'Ours, future 1')
ROW_LAB = ('really moved', 'ours', 'base video model')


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
    """fig2_grid.py's failure rule on the read-out of future 1: share of scored pins where moved (class != STAYED) == truth"""
    f = r['fut'][0]
    ok = [(f.get(k) is not None and f[k] != 'STAYED') == (k in r['truth_moved']) for k in r['keys']]
    return sum(ok) / len(ok)


def pick_fail(ids):
    kit = sorted(d for d in os.listdir(KIT) if d.startswith('scene_'))
    assert kit == ids[0:120:5], 'demo recordings are not every fifth of the sorted list'
    shares = {s: share_right(L.rec(s)) for s in kit}
    order = sorted(kit, key=lambda s: (shares[s], ids.index(s)))
    out = []
    for rank, s in enumerate(order[:N_FAIL], 1):
        r = L.rec(s)
        assert has_files(r), ('missing file', s)
        out.append((rank, None, r))
    return out, [(s, round(shares[s], 3)) for s in order]


def outline(ax, ids, k, crop):
    X0, Y0, X1, Y1 = crop
    m = (ids[Y0:Y1, X0:X1] == k).astype(float)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    # G4: white mark with a thin black edge
    ax.contour(xx + 0.5, yy + 0.5, m, levels=[0.5], colors='black', linewidths=OUT_LW + 0.6)
    ax.contour(xx + 0.5, yy + 0.5, m, levels=[0.5], colors='white', linewidths=OUT_LW)


def text_w(fig, t):
    return t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi


def main():
    S.apply()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids = L.dev_ids()
    assert ids == sorted(ids)
    rule, log = pick_rule(ids)
    fail, fail_order = pick_fail(ids)
    got = [r['short'].split('_')[-1] for _, _, r in rule + fail]
    ids_match = got == EXPECTED
    print('five recordings', got, 'equal expected' if ids_match else 'DIFFER FROM EXPECTED %s' % EXPECTED)

    groups = [('rule', 'Picked by rule: positions %s of the sorted development list (126 recordings)'
               % ', '.join(str(p) for p in POSITIONS), rule),
              ('fail', 'Failure cases: of 24 recordings, the two whose first future calls the fewest pins right as moved or not', fail)]
    SW = W - 4 * TW - 3 * GAP - SGAP
    FIG_H = HEAD + 2 * GLAB + GSEP + 5 * TH + (len(rule) - 1 + len(fail) - 1) * RGAP + PADB
    assert FIG_H <= 4.65 + 1e-9, FIG_H
    fig = plt.figure(figsize=(W, FIG_H))
    to_fig = lambda x, y, w, h: [x / W, y / FIG_H, w / W, h / FIG_H]
    texts = {}

    def put(key, x, y, s, avail=None, **kw):
        kw.setdefault('fontsize', S.FS)
        t = fig.text(x / W, y / FIG_H, s, **kw)
        wd = text_w(fig, t)
        if avail is not None:
            assert wd <= avail + 1e-3, ('text too wide', key, round(wd, 3), round(avail, 3))
        texts[key] = round(wd, 3)
        return t

    # column headers (once, top); the two method headers carry their colour square
    sq = 0.075
    ybase = FIG_H - HEAD + 0.05
    for c, lab in enumerate(COLS):
        xc = c * (TW + GAP) + TW / 2
        if c in (2, 3):
            col = S.C_VIDEO if c == 2 else S.C_OURS
            t = put('head %d' % c, xc + (sq + 0.04) / 2, ybase, lab, TW, ha='center', va='bottom')
            x_sq = xc + (sq + 0.04) / 2 - texts['head %d' % c] / 2 - 0.04 - sq
            fig.add_artist(Rectangle((x_sq / W, (ybase + 0.012) / FIG_H), sq / W, sq / FIG_H, transform=fig.transFigure,
                                     facecolor=col, edgecolor='black', linewidth=0.4))
        else:
            put('head %d' % c, xc, ybase, lab, TW, ha='center', va='bottom')
    xs0 = 4 * TW + 3 * GAP + SGAP
    put('head strip', xs0 + SW / 2, ybase, 'Scored pins, left to right; filled = moved', SW, ha='center', va='bottom',
        fontsize=S.FS_MIN)

    rows_json = []
    ytop = FIG_H - HEAD
    lab_w = None
    for gi, (gname, glab, picks) in enumerate(groups):
        if gi:
            ytop -= GSEP
        gtop = ytop
        ytop -= GLAB
        lx = 0.0 if gname == 'rule' else 0.05
        pl = S.panel_label(fig, '(a)' if gname == 'rule' else '(b)', lx / W, (ytop + 0.05) / FIG_H, va='bottom')
        plw = text_w(fig, pl) + 0.06
        put('group ' + gname, lx + plw, ytop + 0.05, glab, (W - 2.3 if gname == 'rule' else W - 0.1) - plw,
            ha='left', va='bottom')
        if gname == 'rule':
            put('key outline', W, ytop + 0.05, 'Outlined: pins that really moved', 2.2, ha='right', va='bottom')
        for i, (pos, used, r) in enumerate(picks):
            yt = ytop - i * (TH + RGAP)
            y = yt - TH
            bx = L.pin_boxes(r)
            assert set(bx) == set(r['keys']), ('a scored pin has no anchor mask', r['short'])
            moved = [k for k in r['truth_moved'] if k in bx]
            crop = L.crop_box(bx, aspect=ASPECT, pad=0.16)
            ids_look = L.ids_mask(r['short'], r['cam'], r['t_turn'])
            assert r['files']['look'][-1].endswith('/%05d.jpg' % r['t_turn']), 'mask frame is not the last look frame'
            f = r['files']
            X0, Y0, X1, Y1 = crop
            for c, p in enumerate((f['look'][-1], f['real'], f['base'], f['ours'][0])):
                ax = fig.add_axes(to_fig(c * (TW + GAP), y, TW, TH))
                ax.imshow(L.load(p)[Y0:Y1, X0:X1], extent=(X0, X1, Y1, Y0), interpolation='lanczos')
                ax.set_xlim(X0, X1); ax.set_ylim(Y1, Y0)
                if c == 0:
                    for k in moved:
                        outline(ax, ids_look, k, crop)
                S.frame_border(ax)
            # ---- per-pin strip
            order = sorted(r['keys'], key=lambda k: ((bx[k][0] + bx[k][2]) / 2, k))
            truth = [int(k in r['truth_moved']) for k in order]
            mv = lambda cl: cl is not None and cl != 'STAYED'
            ours = [int(mv(r['fut'][0].get(k))) for k in order]
            base = [int(mv(r['base'].get(k))) for k in order]
            sid = r['short'].split('_')[-1]
            n = r['counts']
            nm, nr = n['true_moved'], n['n'] - n['true_moved']
            # the strip's own tallies must equal the photolib counts (hit rule == moved rule on these rows)
            tally = dict(ours_hit=sum(o and t for o, t in zip(ours, truth)), ours_fa=sum(o and not t for o, t in zip(ours, truth)),
                         base_hit=sum(b and t for b, t in zip(base, truth)), base_fa=sum(b and not t for b, t in zip(base, truth)))
            same = all(tally[a] == n[a] for a in tally)
            put('rec ' + sid, xs0, yt - 0.005, 'Recording %s' % sid, SW, ha='left', va='top')
            ry = [yt - 0.205, yt - 0.315, yt - 0.425]    # centres of the three circle rows
            labs = []
            for j, lab in enumerate(ROW_LAB):
                labs.append(put('rowlab %s %d' % (sid, j), xs0, ry[j], lab, SW, ha='left', va='center_baseline',
                                fontsize=S.FS_MIN))
            if lab_w is None:
                lab_w = max(texts['rowlab %s %d' % (sid, j)] for j in range(3))
            cx0 = xs0 + lab_w + 0.08
            pitch = 0.098                                   # in, same in every row
            cxs = [cx0 + q * pitch for q in range(len(order))]
            assert cxs[-1] + CIRC_MS / 144 + 0.01 <= W + 1e-6, ('strip circles leave the box', cxs[-1])
            assert pitch - CIRC_MS / 72 >= 0.02, 'circles too close'
            ax = fig.add_axes(to_fig(xs0, y, SW, TH))
            ax.set_xlim(xs0, xs0 + SW); ax.set_ylim(y, yt); ax.axis('off')
            for j, (vals, col) in enumerate(((truth, 'black'), (ours, S.C_OURS), (base, S.C_VIDEO))):
                for cx, v in zip(cxs, vals):
                    ax.plot([cx], [ry[j]], 'o', ms=CIRC_MS, mew=CIRC_EW, mec='black' if j == 0 else col,
                            mfc=col if v else 'white', clip_on=False)
            # faint column guides so a pin's three circles read as one column
            for cx in cxs:
                ax.plot([cx, cx], [ry[0] + 0.03, ry[2] - 0.03], color=S.C_GRID, lw=0.4, zorder=0)
            cnt = ('Ours moves %d of %d and %d of %d resting;\nbase video model %d and %d.'
                   % (n['ours_hit'], nm, n['ours_fa'], nr, n['base_hit'], n['base_fa']))
            put('count ' + sid, xs0, y + 0.008, cnt, SW, ha='left', va='bottom', fontsize=S.FS_MIN, linespacing=1.1)
            rows_json.append(dict(
                recording=sid, scene=r['scene'], group=gname,
                sorted_list_position=pos if gname == 'rule' else None, position_used=used,
                failure_rank=pos if gname == 'fail' else None,
                share_pins_right_future1=round(share_right(r), 3), camera=r['cam'], look_frames=r['look'],
                t_turn=r['t_turn'], t_return=r['t_return'], fold=r['fold'],
                files=dict(look_last=f['look'][-1], real=f['real'], base=f['base'], ours=f['ours'][0]),
                crop_xyxy=list(crop),
                pins_left_to_right=order, pin_centre_x_px=[(bx[k][0] + bx[k][2]) / 2 for k in order],
                truth_moved=truth, ours_future1_moves=ours, base_seed0_moves=base,
                ours_future1_classes=[r['fut'][0].get(k) for k in order], base_seed0_classes=[r['base'].get(k) for k in order],
                counts=n, strip_tally=tally, strip_tally_equals_counts=same,
                ours_future1_exact=bool(r['fut_match'][0]) if r['fut_match'] else None,
                ours_any_of_4_exact=any(r['fut_match'])))
            assert same, ('strip tally differs from photolib counts', sid, tally, n)
        last_y = ytop - (len(picks) - 1) * (TH + RGAP) - TH
        if gname == 'fail':   # light background block behind the failure rows (label included)
            fig.add_artist(Rectangle((0, (last_y - PADB) / FIG_H), 1, (gtop - last_y + PADB) / FIG_H,
                                     transform=fig.transFigure, facecolor=S.C_FAIL_BG, edgecolor='none', zorder=-10))
        ytop = last_y
    stem = L.OUT + '/fig3_grid'
    S.save(fig, stem)
    plt.close(fig)
    json.dump(dict(
        spec='STORY_1218.md ADDENDUM 5 F5 grid; decision.md C84 item 1', short_look=True, development=True, postfix_pictures=True,
        rule='rule rows: positions %s (1-based) of data/train126_ids.txt (every second of %s); failure rows: first %d of the '
             '24 recordings (every fifth of the sorted list) sorted by share of pins whose future-1 call (moved or not) equals '
             'the truth, ties by list order' % (POSITIONS, POS_ALL, N_FAIL),
        expected_ids=EXPECTED, ids_drawn=got, ids_equal_expected=ids_match, replacements=log,
        failure_order_share_right=fail_order,
        strip='circles left to right = pins ordered by x centre of the read-out anchor mask in the last look frame; '
              'filled = moved (truth outcome 1 / call not STAYED)',
        sources=dict(truth=L.DF + '/oo/T2/scores/pins_p0.json (FROZEN, outcome)', ours=L.DF + '/oo/T3r4/T0_SYS_p0.json per_sample[0]',
                     base=L.DF + '/oo/T3r4/BASE_p0.json per_sample[0]', real_readout=L.DF + '/oo/T3r4/T0_SYS_p0.json real',
                     dev_list=L.DEV_LIST, demo_kit=KIT),
        totals={g: {a: sum(d['counts'][a] for d in rows_json if d['group'] == g)
                    for a in ('n', 'true_moved', 'ours_hit', 'ours_fa', 'base_hit', 'base_fa')} for g in ('rule', 'fail')},
        fig_in=dict(w=W, h=round(FIG_H, 3)), frame_in=dict(w=TW, h=round(TH, 3)), strip_in=dict(w=round(SW, 3)),
        text_width_in=texts, rows=rows_json), open(stem + '.json', 'w'), indent=1)
    for d in rows_json:
        print(d['group'], d['recording'], 'order', d['pins_left_to_right'], 'truth', d['truth_moved'], 'ours',
              d['ours_future1_moves'], 'base', d['base_seed0_moves'], d['counts'])
    print('fig', W, round(FIG_H, 3), 'strip w', round(SW, 3), 'replacements', log)


if __name__ == '__main__':
    main()
