"""Print-size fig1 for the 8-page paper (6.875 in wide, text >= 5.5 pt). Same panels and data as code/fig1.py, but it READS
tables/fig1b.csv (written by fig1.py) instead of recomputing it, so no table is rewritten. Panel (c) from tables/rows_by_point.csv.
    python figp_fig1.py -> report/figp_fig1.png/.pdf
"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
R = list(csv.DictReader(open(OO + '/tables/rows_by_point.csv')))
T = [dict(r, mean=float(r['mean']), ci_lo=float(r['ci_lo']), ci_hi=float(r['ci_hi']), n_pins=int(r['n_pins']))
     for r in csv.DictReader(open(OO + '/tables/fig1b.csv'))]
ROWS = [('REAL', 'real'), ('READOUT-REAL', 'read-out,\nreal frames'), ('VIDEO', 'video\n(1.3B)'), ('A0', 'physics\n(A0)'),
        ('STEPB2M', 'learned\n(STEPB2M)'), ('EGB-T_s0', 'EGB-T'), ('EGB-L_s0', 'EGB-L')]
HATCH = {'REAL': '', 'READOUT-REAL': '', 'VIDEO': '.....', 'A0': '//////', 'STEPB2M': '\\\\\\\\\\\\', 'EGB-T_s0': 'xxxx',
         'EGB-L_s0': '----'}
FACE = {'REAL': '0.25', 'READOUT-REAL': '0.75'}
plt.rcParams.update({'font.size': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'axes.linewidth': 0.6,
                     'hatch.linewidth': 0.4})


def get(p, sub, row, col):
    for r in R:
        if r['point'] == str(p) and r['subset'] == sub and r['row'] == row:
            return float(r[col]) if r[col] else None
    return None


fig = plt.figure(figsize=(6.875, 4.0))
# (a) protocol
ax = fig.add_axes([0.0, 0.57, 0.47, 0.40]); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis('off')
ax.text(0.0, 5.9, '(a) protocol', fontsize=7, va='top')
ax.text(0.0, 5.05, 'moved: > 2 cm or tilt > 45 deg, from $t_\\mathrm{turn}$ to $t_\\mathrm{return}$; fell: tilt > 45 deg', fontsize=5.8)
ax.text(0.0, 4.45, 'movers / survivors: seen moving / at rest at the end of the look', fontsize=5.8)
for x, t, c in ((0.0, 'look\n(camera sees)', '0.85'), (3.6, 'away\n(nothing seen)', 'white'), (7.2, 'return\n(score every pin)', '0.85')):
    ax.add_patch(FancyBboxPatch((x, 2.3), 2.7, 1.6, boxstyle='square,pad=0', fc=c, ec='k', lw=0.6))
    ax.text(x + 1.35, 3.1, t, ha='center', va='center', fontsize=6)
for a, b in ((2.7, 3.6), (6.3, 7.2)):
    ax.add_patch(FancyArrowPatch((a, 3.1), (b, 3.1), arrowstyle='->', mutation_scale=7, color='k', lw=0.6))
ax.annotate('', xy=(9.95, 1.3), xytext=(0.0, 1.3), arrowprops=dict(arrowstyle='->', color='k', lw=0.6))
for x, lab in ((0.8, '$t_\\mathrm{turn}$'), (2.7, 'look ends:\n$t_\\mathrm{turn}$ + 0, 2, 8'), (8.6, '$t_\\mathrm{return}$')):
    ax.plot([x, x], [1.1, 1.5], color='k', lw=0.6); ax.text(x, 0.05, lab, ha='center', fontsize=5.8)


def bars(ax, point, groups, title, real=True):
    rows = [r for r in ROWS if real or r[0] != 'REAL']
    for gi, g in enumerate(groups):
        for i, (row, lab) in enumerate(rows):
            r = [t for t in T if t['point'] == str(point) and t['group'] == g and t['row'] == row]
            x = gi * (len(rows) + 1) + i
            if not r:
                continue
            r = r[0]
            ax.bar(x, r['mean'], width=0.8, color=FACE.get(row, 'white'), ec='k', hatch=HATCH[row], lw=0.5)
            if row != 'REAL':
                ax.errorbar(x, r['mean'], yerr=[[r['mean'] - r['ci_lo']], [r['ci_hi'] - r['mean']]], color='k', lw=0.5,
                            capsize=1)
        n = [t for t in T if t['point'] == str(point) and t['group'] == g][0]['n_pins']
        ax.text(gi * (len(rows) + 1) + (len(rows) - 1) / 2, 1.1, '%s (%d pins)' % (g, n), ha='center', fontsize=6,
                fontweight='bold')
    ax.set_xticks([gi * (len(rows) + 1) + i for gi in range(len(groups)) for i in range(len(rows))])
    ax.set_xticklabels([r[1] for r in rows] * len(groups), fontsize=5, rotation=90)
    ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(title, loc='left', fontsize=6.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


fig.text(0.0, 0.485, '(b) predicted vs real move rate (mean p; video: share of 4 seeds the read-out calls moved)', fontsize=7)
ax = fig.add_axes([0.065, 0.17, 0.42, 0.25])
bars(ax, 8, ('movers', 'survivors'), '(b1) +8, by what was seen')
ax.set_ylabel('mean predicted p(moved)', fontsize=6)
ax = fig.add_axes([0.565, 0.17, 0.42, 0.25])
bars(ax, 0, ('really moved', 'stayed'), '(b2) +0, by what happened (ideal 1 / 0)', real=False)
for y in (0.0, 1.0):
    ax.axhline(y, color='0.5', lw=0.5, ls=':')
# (c) Brier along the look
for j, (col, lo, hi, lab) in enumerate((('brier_moved', 'ci_lo', 'ci_hi', 'moved'), ('brier_fell', 'ci_lo_f', 'ci_hi_f', 'fell'))):
    ax = fig.add_axes([0.575 + j * 0.215, 0.62, 0.18, 0.30])
    if j == 0:
        ax.set_title('(c) Brier along the look (all pins; lower is better)', loc='left', fontsize=7)
    sty = [('FROZEN', '0.6', 'o', ':'), ('A0', 'k', 's', '-'), ('STEPB2M', 'k', '^', '--'), ('EGB-T_s0', '0.3', 'D', '-.'),
           ('CLIMRANK', '0.5', 'x', ':')]
    for row, c, mk, ls in sty:
        xs, ys, el, eh = [], [], [], []
        for k, p in enumerate((0, 2, 8)):
            v = get(p, 'all', row, col)
            if v is None:
                continue
            xs.append(k); ys.append(v); el.append(v - get(p, 'all', row, lo)); eh.append(get(p, 'all', row, hi) - v)
        if xs:
            ax.errorbar(xs, ys, yerr=[el, eh], color=c, marker=mk, ls=ls, lw=0.7, ms=2, capsize=1,
                        label={'EGB-T_s0': 'EGB-T', 'A0': 'physics (A0)', 'STEPB2M': 'learned', 'FROZEN': 'persistence',
                               'CLIMRANK': 'climatology'}.get(row, row))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['+0', '+2', '+8'])
    ax.set_xlabel(lab, fontsize=6, labelpad=1); ax.set_ylim(0, 0.46)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if j == 0:
        H, L = ax.get_legend_handles_labels()
fig.legend(H, L, fontsize=5, frameon=False, loc='center', bbox_to_anchor=(0.775, 0.515), ncol=5, handlelength=1.5,
           columnspacing=0.8)
for ext in ('png', 'pdf'):
    fig.savefig(OO + '/report/figp_fig1.' + ext, dpi=300)
print('figp_fig1 written from tables/fig1b.csv and tables/rows_by_point.csv')
