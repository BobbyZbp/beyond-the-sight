"""fig3_roc (card FIG3-ROC, Dec 18; STORY_1218.md ADDENDUM 5, "F3 roc").

Hit rate H against false-alarm rate F at the short look, one point per row of Table 1:
development filled, test open, a thin line joining the two points of a row.
The prompted row ("told the pins are hit") has three development points (P1, P2, P3) and one test point (P1).

Reads (nothing typed in), the same files and keys report2_numbers.py reads for the Table 1 cells:
  tables/postfix/R1_which_objects_fall.csv   point +0, group ALL126, columns H3, F3   (development)
  tables/night/test_rows.csv                 point +0, group ALL47,  columns H3, F3   (test)
  report2/common/numbers2.tex                printed macros, read only to compare (nothing is drawn from it)
Writes report2/common/fig3_roc.pdf (vector), .png (300 dpi), .json (every drawn number with its source and key,
and the comparison with the printed values).
Iso-sensitivity curves: Phi^-1(H) - Phi^-1(F) = d' for d' = 1, 2, 3 (plain definition, no small-sample correction).
"""
import json
import re
import sys
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import fig3_style as S

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
DEV = 'tables/postfix/R1_which_objects_fall.csv'
TST = 'tables/night/test_rows.csv'
NUM = 'report2/common/numbers2.tex'
OUT = OO + '/report2/common/fig3_roc'
PRIME = '\u2032'

# Table 1 rows: (label, csv row id, macro stem, colour, marker)
ROWS = [
    ('real returned frames', 'REAL', 'Real', S.C_REAL, S.M_REAL),
    ('base video model', 'BASE', 'Base', S.C_VIDEO, S.M_VIDEO),
    ('tuned on real footage', 'LORA_D', 'Tuned', S.C_VIDEO, S.M_VIDEO),
    ('told the pins are hit', 'P1', 'PromptOne', S.C_VIDEO, S.M_VIDEO),
    ('VACE-14B', 'VACE14B', 'Big', S.C_VIDEO, S.M_VIDEO),
    ('LTX-Video', 'LTXV4', 'Ltx', S.C_VIDEO, S.M_VIDEO),
    ('last-frame copy', 'FROZEN_VIDEO', 'Copy', S.C_COPY, S.M_COPY),
    ('physics without the selector', 'NAIVE', 'Phys', S.C_PHYS, S.M_PHYS),
    ('ours', 'METHOD', 'Ours', S.C_OURS, S.M_OURS),
]
EXTRA_DEV = ['P2', 'P3']   # the other two prompts, development only


def load(rel, group):
    d = pd.read_csv(OO + '/' + rel, dtype={'point': str})
    d['csv_line'] = d.index + 2          # header is line 1
    d = d[(d['point'] == '+0') & (d['group'] == group)]
    assert not d.duplicated(subset=['row']).any()
    return d.set_index('row')


dev = load(DEV, 'ALL126')
tst = load(TST, 'ALL47')
n_dev = int(dev.loc['METHOD', 'n_rec'])
n_tst = int(tst.loc['METHOD', 'n_rec'])

# ---------------------------------------------------------------- drawn values and their sources
drawn = []
def rec(rid, split, df, rel, grp):
    r = df.loc[rid]
    drawn.append(dict(row=rid, split=split, H=float(r['H3']), F=float(r['F3']), file=rel,
                      key='line %d [point=+0;group=%s;row=%s] columns H3, F3' % (r['csv_line'], grp, rid)))
    return float(r['F3']), float(r['H3'])

pts = {}
for _, rid, _, _, _ in ROWS:
    pts[(rid, 'dev')] = rec(rid, 'development', dev, DEV, 'ALL126')
    pts[(rid, 'test')] = rec(rid, 'test', tst, TST, 'ALL47')
for rid in EXTRA_DEV:
    pts[(rid, 'dev')] = rec(rid, 'development', dev, DEV, 'ALL126')

# ---------------------------------------------------------------- figure
S.apply()
W, Hh = S.W_SINGLE, 2.75
fig = plt.figure(figsize=(W, Hh))
side = 2.28                       # axes are square (equal aspect, both axes 0..1)
left, bottom = 0.40, 0.36
ax = fig.add_axes([left / W, bottom / Hh, side / W, side / Hh])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal')
ticks = [0, 0.25, 0.5, 0.75, 1]
tl = ['0', '.25', '.5', '.75', '1']
ax.set_xticks(ticks); ax.set_xticklabels(tl)
ax.set_yticks(ticks); ax.set_yticklabels(tl)
ax.set_xlabel('false-alarm rate F (resting pins called moved)', labelpad=2)
ax.set_ylabel('hit rate H (moved pins called moved)', labelpad=2)

# iso-sensitivity curves (plain definition) and the chance diagonal
f = norm.cdf(np.linspace(-6, 6, 600))
for dp in (1, 2, 3):
    ax.plot(f, norm.cdf(norm.ppf(f) + dp), color=S.C_GRID, lw=S.LW_CI, zorder=1, clip_on=True)
ax.plot([0, 1], [0, 1], color='black', lw=S.LW_AXIS, ls=(0, (4, 2.5)), zorder=1)
MEW = 0.9   # marker edge width: fig3_style has no constant for it

# labels of the iso curves, at the top where they run into the upper edge
FS_SMALL = S.FS_MIN
iso_lab = {}
for dp, hy in ((1, 0.955), (2, 0.955), (3, 0.955)):
    fx = norm.cdf(norm.ppf(hy) - dp)
    iso_lab[dp] = ax.text(fx + 0.012, hy, 'd%s = %d' % (PRIME, dp), fontsize=FS_SMALL, color=S.C_NOTE,
                          ha='left', va='center', zorder=2)
# "chance" along the diagonal, near the top right end, below the line
chance = ax.text(0.969, 0.898, 'chance', rotation=45, rotation_mode='anchor', fontsize=FS_SMALL,
                 color='black', ha='center', va='center', zorder=2)

# one short note along the diagonal, above the line (upper-left side)
t_c, off = 0.645, 0.058
note = ax.text(t_c - off, t_c + off, 'more hits, more false alarms', rotation=45, rotation_mode='anchor',
               fontsize=FS_SMALL, color=S.C_NOTE, ha='center', va='center', zorder=2)

# points: test open first, development filled on top; a thin line joins the two
def mk(x, y, col, m, filled, z, ms=S.MS):
    ax.plot([x], [y], ls='none', marker=m, ms=ms, mfc=col if filled else 'white', mec=col,
            mew=MEW, zorder=z, clip_on=False)

ringed = []
for _, rid, _, col, m in ROWS:
    (fd, hd), (ft, ht) = pts[(rid, 'dev')], pts[(rid, 'test')]
    zb = 0 if rid == 'FROZEN_VIDEO' else 3     # the copy at (0, 0) goes underneath the LTX-Video points
    ax.plot([fd, ft], [hd, ht], color=col, lw=S.LW_AXIS, zorder=zb, clip_on=False)
    same = np.hypot(fd - ft, hd - ht) < 0.02   # closer than a marker: draw the test point as a larger ring
    if same:
        ringed.append(rid)
    if same:   # larger ring with a see-through face, so that nothing beneath it is hidden
        ax.plot([ft], [ht], ls='none', marker=m, ms=S.MS * 1.7, mfc='none', mec=col, mew=MEW,
                zorder=zb + 1, clip_on=False)
    else:
        mk(ft, ht, col, m, False, zb + 1)
    mk(fd, hd, col, m, True, zb + 2)
for rid in EXTRA_DEV:
    fd, hd = pts[(rid, 'dev')]
    mk(fd, hd, S.C_VIDEO, S.M_VIDEO, True, 5)

# direct labels: (text, anchor point key, text position, ha, va, leader?)
def P(rid, s='dev'):
    return pts[(rid, s)]

lab_specs = [
    ('real returned frames', P('REAL'), (0.075, 0.87), 'left', 'center', True),
    ('ours', P('METHOD', 'test'), (0.145, 0.715), 'right', 'center', True),
    ('physics without\nthe selector', P('NAIVE'), (0.43, 0.375), 'left', 'center', True),
    ('tuned on real footage', P('LORA_D'), (0.365, 0.285), 'left', 'center', True),
    ('base video model', P('BASE', 'test'), (0.225, 0.178), 'left', 'center', True),
    ('LTX-Video', P('LTXV4'), (0.225, 0.113), 'left', 'center', True),
    ('last-frame copy', P('FROZEN_VIDEO'), (0.225, 0.048), 'left', 'center', True),
    ('VACE-14B', P('VACE14B'), (0.805, 0.585), 'left', 'center', True),
    ('told the pins\nare hit\n(three prompts)', [P('P1'), P('P3')], (0.872, 0.742), 'left', 'center', 'all'),   # P2 sits between P1's two points
]
labels = []
for text, anchor, (tx, ty), ha, va, lead in lab_specs:
    t = ax.text(tx, ty, text, ha=ha, va=va, fontsize=S.FS, color='black', zorder=7, linespacing=1.0)
    for a in (anchor if isinstance(anchor, list) else [anchor]):
        labels.append((t, a, lead))

# key, lower right
h = [Line2D([], [], ls='none', marker='o', ms=S.MS, mfc=S.C_NOTE, mec=S.C_NOTE, mew=MEW, label='development (%d)' % n_dev),
     Line2D([], [], ls='none', marker='o', ms=S.MS, mfc='white', mec=S.C_NOTE, mew=MEW, label='test (%d)' % n_tst)]
leg = ax.legend(handles=h, loc='lower right', bbox_to_anchor=(1.13, 0.0), frameon=False, handlelength=0.8,
                handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25, fontsize=S.FS)

# leader lines: from the label's bbox edge to just outside the marker
fig.canvas.draw()
rend = fig.canvas.get_renderer()
inv = ax.transData.inverted()
for t, (px, py), lead in labels:
    if not lead:
        continue
    bb = t.get_window_extent(rend).transformed(inv)
    # nearest point of the label box to the marker
    cx = min(max(px, bb.x0), bb.x1)
    cy = min(max(py, bb.y0), bb.y1)
    dx, dy = px - cx, py - cy
    dist = np.hypot(dx, dy)
    if dist < 0.07 and lead != 'all':      # label sits right beside its marker: no leader
        continue
    gap0, gap1 = 0.012, 0.026          # gap at the label and at the marker (axes units)
    sx, sy = cx + dx / dist * gap0, cy + dy / dist * gap0
    ex, ey = px - dx / dist * gap1, py - dy / dist * gap1
    ax.plot([sx, ex], [sy, ey], color='black', lw=S.LW_FRAME * 0.8, zorder=6, clip_on=False)

# ---------------------------------------------------------------- collision check (labels vs labels, markers, axes)
fig.canvas.draw()
problems = []
texts = list(dict.fromkeys(t for t, _, _ in labels)) + list(iso_lab.values())
bbs = [t.get_window_extent(rend).expanded(1.0, 1.0) for t in texts]
names = [t.get_text().replace('\n', ' ') for t in texts]
for i in range(len(bbs)):
    for j in range(i + 1, len(bbs)):
        if bbs[i].overlaps(bbs[j]):
            problems.append('labels overlap: %s / %s' % (names[i], names[j]))
axbb = ax.get_window_extent(rend)
pad = 1.5
for b, n in zip(bbs, names):
    figw = fig.bbox.x1
    if b.x0 < axbb.x0 + pad or b.y0 < axbb.y0 + pad or b.x1 > figw - 1 or b.y1 > axbb.y1:
        problems.append('label touches or leaves the axes: %s' % n)
r_mark = S.MS / 72 * fig.dpi / 2 + 1.0
for (rid, s), (fx, hy) in pts.items():
    xp, yp = ax.transData.transform((fx, hy))
    for b, n in zip(bbs, names):
        if b.x0 - r_mark < xp < b.x1 + r_mark and b.y0 - r_mark < yp < b.y1 + r_mark:
            problems.append('label touches marker: %s / %s %s' % (n, rid, s))
# rotated texts (45 deg): test in the frame u along the diagonal, v across it (axes units = data units)
ppu = axbb.width
def uv(x, y):
    return (x + y) / np.sqrt(2), (y - x) / np.sqrt(2)
for rt in (chance, note):
    tmp = ax.text(0, 0, rt.get_text(), fontsize=rt.get_fontsize())
    tb = tmp.get_window_extent(rend); tmp.remove()
    L, Ht = tb.width / ppu, tb.height / ppu
    u0, v0 = uv(*rt.get_position())
    n = rt.get_text()
    if (v0 - Ht / 2) < 0.004 < (v0 + Ht / 2) + 0.008 and (v0 + Ht / 2) > -0.004 and (v0 - Ht / 2) < 0.004:
        problems.append('rotated text touches the diagonal: %s' % n)
    rm = (S.MS * 1.7 / 72 / 2) * fig.dpi / ppu   # generous marker radius in data units
    for (rid, sp), (fx, hy) in pts.items():
        u, v = uv(fx, hy)
        if abs(u - u0) < L / 2 + rm and abs(v - v0) < Ht / 2 + rm:
            problems.append('rotated text touches marker: %s / %s %s' % (n, rid, sp))
    for b, bn in zip(bbs, names):
        bd = b.transformed(ax.transData.inverted())
        for xx in np.linspace(bd.x0, bd.x1, 12):
            for yy in np.linspace(bd.y0, bd.y1, 5):
                u, v = uv(xx, yy)
                if abs(u - u0) < L / 2 and abs(v - v0) < Ht / 2:
                    problems.append('rotated text overlaps label: %s / %s' % (n, bn)); break
            else:
                continue
            break
    print('rotated %s: u %.3f..%.3f, v %.3f..%.3f' % (n, u0 - L / 2, u0 + L / 2, v0 - Ht / 2, v0 + Ht / 2))
lb = leg.get_window_extent(rend)
for b, n in zip(bbs, names):
    if b.overlaps(lb):
        problems.append('label overlaps key: %s' % n)
for p in problems:
    print('LAYOUT:', p)

S.save(fig, OUT)

# ---------------------------------------------------------------- comparison with the printed Table 1 values
tex = open(OO + '/' + NUM).read()
def macro(name):
    m = re.search(r'\\newcommand\{\\%s\}\{([^}]*)\}' % name, tex)
    return m.group(1) if m else None

def r2(v):
    return str(Decimal('%.4f' % v).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))

comp = []
stem = {rid: st for _, rid, st, _, _ in ROWS}
for d in drawn:
    rid = d['row']
    sp = 'Dev' if d['split'] == 'development' else 'Test'
    for m in ('H', 'F'):
        mine = r2(d[m])
        if rid in stem:
            name = 'Q%s%s%s' % (stem[rid], m, sp)
            printed = macro(name)
            ok = printed == mine
        else:   # P2, P3: only the range over P1-P3 is printed; check the value lies in it
            name = 'QPrompt%sRange' % m
            printed = macro(name)
            lo, hi = [Decimal(x) for x in printed.split(' to ')]
            ok = lo <= Decimal(mine) <= hi
        comp.append(dict(row=rid, split=d['split'], measure=m, drawn=d[m], drawn_2dp=mine, macro=name,
                         printed=printed, agree=bool(ok)))
# the range end points themselves
for m in ('H', 'F'):
    vals = [r2(pts[(r, 'dev')][1 if m == 'H' else 0]) for r in ('P1', 'P2', 'P3')]
    rng = '%s to %s' % (min(vals, key=Decimal), max(vals, key=Decimal))
    comp.append(dict(row='P1-P3', split='development', measure=m + ' range', drawn_2dp=rng,
                     macro='QPrompt%sRange' % m, printed=macro('QPrompt%sRange' % m),
                     agree=rng == macro('QPrompt%sRange' % m)))
n_ok = sum(c['agree'] for c in comp)
print('comparison: %d of %d agree' % (n_ok, len(comp)))
for c in comp:
    if not c['agree']:
        print('MISMATCH', c)

json.dump(dict(figure='fig3_roc', size_in=[W, Hh], n_dev=n_dev, n_test=n_tst,
               n_source={'development': DEV + ' row METHOD (+0, ALL126) column n_rec',
                         'test': TST + ' row METHOD (+0, ALL47) column n_rec'},
               test_point_drawn_as_larger_ring=ringed,
               iso_curves='Phi^-1(H) - Phi^-1(F) = 1, 2, 3 (no small-sample correction)',
               points=drawn, comparison_with_numbers2=comp, layout_problems=problems),
          open(OUT + '.json', 'w'), indent=1)
print('wrote', OUT + '.pdf/.png/.json', '| points', len(drawn), '| layout problems', len(problems))
