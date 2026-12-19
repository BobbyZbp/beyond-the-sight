"""fig3_coverage (card FIG3-COVCUBE, Dec 18; STORY_1218.md ADDENDUM 5, F4). New file; fig2v2_coverage.py stays untouched.

Same data and loaders as fig2v2_coverage.py, new look (fig3_style). State coverage against the number of futures K
(1, 2, 4, 8, 16), development, 126 recordings: (a) short look, (b) long look, shared K axis.
Read at run time (no result number typed in):
  tables/night/e1_coverage_at_k.csv  rows METHOD (ours), NAIVE (physics without the selector), B (chance: K base-rate
                                     guesses), SUMMARY particles_hold_truth (1,000 rollouts contain the real outcome)
  tables/night/e1_control.csv        per-recording control; checks the SUMMARY means and the recording count
  tables/postfix/R2_coverage.csv     K = 4 frame coverage (pictures through the read-out): BASE (base video model) and
                                     METHOD (ours); UPPER_BOUND row gives the number of rollouts (1000)
Writes report2/common/fig3_coverage.pdf (vector, 3.25 x 2.85 in), .png (300 dpi), .json (every drawn number + source).
"""
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
sys.path.insert(0, OO + '/code')
import fig3_style as S  # noqa: E402
from fig3_clash import check  # noqa: E402

E1 = OO + '/tables/night/e1_coverage_at_k.csv'
CTL = OO + '/tables/night/e1_control.csv'
R2 = OO + '/tables/postfix/R2_coverage.csv'
OUT = OO + '/report2/common/fig3_coverage'

S.apply()
e1 = pd.read_csv(E1, dtype={'point': str})
ctl = pd.read_csv(CTL, dtype={'point': str})
r2 = pd.read_csv(R2, dtype={'point': str}).drop_duplicates(subset=['point', 'row', 'K'])
REC = []   # (key, value, source)


def curve(point, row):
    d = e1[(e1['point'] == point) & (e1['row'] == row) & (e1['quantity'] == 'coverage@K')].copy()
    d['K'] = d['K'].astype(float).astype(int)
    d = d.sort_values('K')
    assert d['K'].duplicated().sum() == 0
    return d['K'].to_numpy(), d['value'].to_numpy(), d['lo'].to_numpy(), d['hi'].to_numpy()


def summary(point, prefix):
    d = e1[(e1['point'] == point) & (e1['row'] == 'SUMMARY') & (e1['quantity'].str.startswith(prefix))]
    assert len(d) == 1, (point, prefix)
    return float(d['value'].iloc[0])


def base_point(point, row='BASE'):
    d = r2[(r2['point'] == point) & (r2['row'] == row)]
    K = int(d['K_available'].max())
    d = d[d['K'] == K]
    assert len(d) == 1
    return float(d['coverage'].iloc[0]), int(d['n_rec'].iloc[0]), K


def n_rollouts(point):
    d = r2[(r2['point'] == point) & (r2['row'] == 'UPPER_BOUND')]
    return int(d['K'].iloc[0])


W, H = S.W_SINGLE, 2.85
fig = plt.figure(figsize=(W, H))
AX_L, AX_R = 0.42, 2.30          # inches: axes left and right edge (right gutter holds the direct labels)
PANELS = (('+0', '(a)', 'short look', 1.64), ('+2', '(b)', 'long look', 0.36))
AX_H = 0.97
YMAX = 1.09
texts, lines, markers, polys = [], [], [], []
LAB = dict(fontsize=S.FS_MIN, clip_on=False, zorder=6)
side = dict(size_in=[W, H], panels={})

for point, plab, ptitle, y0 in PANELS:
    ax = fig.add_axes([AX_L / W, y0 / H, (AX_R - AX_L) / W, AX_H / H])
    up = summary(point, 'particles_hold_truth')
    c = ctl[ctl['point'] == point]
    assert abs(c['particles_hold_truth'].mean() - up) < 1e-3
    n_rec = len(c)
    nroll = n_rollouts(point)
    P = dict(n_recordings=n_rec, curves={})
    xs = {}
    for row, col, mk, ms, lw, name in (('B', S.C_NOTE, 'o', 2.2, 0.9, 'chance'),
                                       ('NAIVE', S.C_PHYS, S.M_PHYS, S.MS * 0.8, S.LW_DATA, 'physics without the selector'),
                                       ('METHOD', S.C_OURS, S.M_OURS, S.MS, S.LW_DATA, 'ours')):
        K, v, lo, hi = curve(point, row)
        x = np.log2(K)
        xs[row] = (x, v)
        if row == 'METHOD':
            polys.append(('band ' + point, ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0, zorder=1)))
        ln = ax.plot(x, v, color=col, lw=lw, marker=mk, ms=ms, mec=col, zorder=3, clip_on=False)[0]
        lines.append((name + ' ' + point, ln))
        markers.append((name + ' ' + point, ln))
        P['curves'][name] = dict(K=K.tolist(), value=v.round(4).tolist(),
                                 lo=(lo.round(4).tolist() if row == 'METHOD' else None),
                                 hi=(hi.round(4).tolist() if row == 'METHOD' else None),
                                 source='%s point=%s row=%s quantity=coverage@K' % (E1, point, row))
    hl = ax.axhline(up, color='black', lw=0.9, ls=(0, (4, 2)), zorder=2)
    lines.append(('rollout line ' + point, hl))
    bv, bn, bK = base_point(point)
    mv, mn, mK = base_point(point, 'METHOD')
    assert bn == n_rec and mn == n_rec and mK == bK == 4
    DODGE = 0.18                 # in log2 K: just clear of the K = 4 markers; a thin stub joins each star to K = 4
    x4 = np.log2(bK)
    for yv_, col_ in ((mv, S.C_OURS), (bv, S.C_VIDEO)):
        ax.plot([x4, x4 + DODGE], [yv_, yv_], color=col_, lw=0.7, zorder=2.5, solid_capstyle='butt')
    st_o = ax.plot(x4 + DODGE, mv, ls='none', marker='*', ms=5.5, mfc=S.C_OURS, mec='black', mew=0.5, zorder=5)[0]
    st_b = ax.plot(x4 + DODGE, bv, ls='none', marker='*', ms=5.5, mfc=S.C_VIDEO, mec='black', mew=0.5, zorder=5)[0]
    markers += [('star ours ' + point, st_o), ('star base ' + point, st_b)]
    P['rollouts_contain_real_outcome'] = dict(value=round(up, 4), n_rollouts=nroll,
                                              source='%s point=%s row=SUMMARY quantity=particles_hold_truth*' % (E1, point),
                                              check='equals mean of %s particles_hold_truth' % CTL)
    P['frame_coverage_K4'] = dict(ours=round(mv, 4), base_video_model=round(bv, 4), K=bK,
                                  source='%s point=%s rows METHOD, BASE, K=K_available' % (R2, point))
    side['panels'][ptitle] = P

    ax.set_ylim(0, YMAX)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'])
    ax.set_xlim(-0.2, np.log2(16) + 0.2)
    Ks = curve(point, 'METHOD')[0]
    ax.set_xticks(np.log2(Ks))
    ax.set_xticklabels([str(k) for k in Ks] if point == '+2' else [])
    ax.grid(True, axis='y', zorder=0)
    ax.tick_params(pad=2)
    texts.append(('ylabel ' + point, ax.set_ylabel('state coverage', labelpad=3)))
    texts += [('ytick %s %s' % (point, t.get_text()), t) for t in ax.get_yticklabels()]
    texts += [('xtick %s %s' % (point, t.get_text()), t) for t in ax.get_xticklabels()]

    # panel label (bold) + plain title, above the axes
    ty = (y0 + AX_H + 0.05) / H
    texts.append((plab, S.panel_label(fig, plab, 0.0, ty, va='bottom')))
    texts.append((ptitle, fig.text(0.27 / W, ty, ptitle, fontsize=S.FS, va='bottom', ha='left')))

    # dashed line label, above the line at the left
    t = ax.text(-0.06, up + 0.025, '%s rollouts contain the real outcome: %.2f' % (format(nroll, ','), up),
                ha='left', va='bottom', bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none'), **LAB)
    texts.append(('rollout label ' + point, t))

    # direct labels at the right end of each line, pushed apart so that none overlaps
    xe = np.log2(16) + 0.2 + 0.10
    ends = [('METHOD', S.C_OURS, 'ours', 1), ('NAIVE', S.C_PHYS, 'physics without\nthe selector', 2),
            ('B', S.C_NOTE, 'chance', 1)]
    line_h = 0.118 * YMAX / AX_H * 1.0 / 1.0      # one 7.5 pt line (0.104 in) plus a little, in data units
    ypos, prev = [], None
    for row, col, txt, nl in ends:
        yv = xs[row][1][-1]
        if prev is not None and yv + nl * line_h / 2 > prev:
            yv = prev - nl * line_h / 2
        ypos.append(yv)
        prev = yv - nl * line_h / 2
    for (row, col, txt, nl), yv in zip(ends, ypos):
        t = ax.text(xe, yv, txt, ha='left', va='center', color=col, linespacing=1.0, **LAB)
        texts.append(('end %s %s' % (txt.split()[0], point), t))

    if point == '+2':
        texts.append(('stars note', ax.text(-0.06, up - 0.05, 'stars as in (a)', ha='left', va='top', **LAB)))
        side['stars_note'] = 'stars as in (a)'
    if point == '+0':
        h = [Line2D([], [], ls='none', marker='*', ms=5.5, mfc=S.C_OURS, mec='black', mew=0.5),
             Line2D([], [], ls='none', marker='*', ms=5.5, mfc=S.C_VIDEO, mec='black', mew=0.5)]
        lg = ax.legend(h, ['ours', 'base video model'], title='frame coverage, %d futures' % bK, ncol=1,
                       loc='upper left', bbox_to_anchor=(-0.13, up - 0.022), bbox_transform=ax.transData,
                       title_fontsize=S.FS_MIN, fontsize=S.FS_MIN, alignment='left', handlelength=0.9,
                       handletextpad=0.3, columnspacing=0.9, borderaxespad=0.0, borderpad=0.0, labelspacing=0.32)
        lg.set_zorder(6)
        texts.append(('key title', lg.get_title()))
        texts += [('key ' + t.get_text(), t) for t in lg.get_texts()]
        side['key'] = 'stars = frame coverage of %d futures (pictures through the read-out); ours and base video model' % bK

xl = fig.text(((AX_L + AX_R) / 2) / W, 0.02 / H, 'number of futures K', ha='center', va='bottom', fontsize=S.FS)
texts.append(('xlabel', xl))

clash = check(fig, texts, lines, markers, polys)
for c_ in clash:
    print('CLASH', c_)
side['clashes'] = clash
side['band'] = '95 % recording-bootstrap interval of ours (lo, hi columns of e1_coverage_at_k.csv)'
S.save(fig, OUT)
json.dump(side, open(OUT + '.json', 'w'), indent=1)
print(json.dumps({k: (v['rollouts_contain_real_outcome']['value'], v['frame_coverage_K4'],
                      {n: c['value'] for n, c in v['curves'].items()}) for k, v in side['panels'].items()}))
print('wrote', OUT)
