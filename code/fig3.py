"""fig3, simplified: reliability at +8 from tables/reliability.csv (written by code/robust.py).
2x2 panels: rows = teacher family (A0 vs EGB-T seed 0) and learned family (STEPB2M vs EGB-L seed 0); columns = moved, fell.
Only bins with >= 10 pins are drawn; marker area grows with the number of pins. Output report/fig3_reliability_simple.png."""
import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
R = list(csv.DictReader(open(OO + '/tables/reliability.csv')))
fams = [('(a) physics teacher', 'A0', 'EGB-T_s0'), ('(b) learned rollout', 'STEPB2M', 'EGB-L_s0')]
fig, axs = plt.subplots(2, 2, figsize=(6.4, 6.4))
for i, (lab, base, egb) in enumerate(fams):
    for j, t in enumerate(('moved', 'fell')):
        ax = axs[i, j]
        ax.plot([0, 1], [0, 1], color='0.75', lw=1)
        for m, c, mk, ls, name in ((base, 'k', 'o', '-', base), (egb, '0.45', 's', '--', egb.replace('_s0', ' (seed 0)'))):
            q = [r for r in R if r['point'] == '8' and r['row'] == m and r['target'] == t and int(r['n_pins']) >= 10]
            x = [float(r['mean_p']) for r in q]; y = [float(r['observed']) for r in q]; n = [int(r['n_pins']) for r in q]
            ax.plot(x, y, color=c, ls=ls, lw=1)
            ax.scatter(x, y, s=[6 + 0.15 * k for k in n], color=c, marker=mk, zorder=3, label=name)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
        ax.set_title('%s, %s' % (lab, t), loc='left', fontsize=9)
        if i == 1: ax.set_xlabel('predicted probability')
        if j == 0: ax.set_ylabel('observed rate')
        if j == 0: ax.legend(fontsize=7, frameon=False, loc='upper left')
fig.suptitle('Reliability at +8, all pins, 126 TRAIN recordings (bins of width 0.1 with >= 10 pins;\nmarker area ~ pins per bin). Source: tables/reliability.csv', fontsize=8)
fig.tight_layout(); fig.savefig(OO + '/report/fig3_reliability_simple.png', dpi=150)
print('fig3 simple written')
