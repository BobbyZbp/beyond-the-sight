"""Print-size fig_rank for the 8-page paper (6.875 in wide, text >= 6 pt). Data and ranking code from code/fig_rank.py.
    python figp_rank.py -> report/figp_rank.png/.pdf
"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
from fig_rank import OO, POSE, SCORES, ranks, video_p0  # same data path as the long-version figure

plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6, 'axes.linewidth': 0.6, 'hatch.linewidth': 0.5})


def main():
    fig = plt.figure(figsize=(6.875, 2.3))
    # (a)
    ax = fig.add_axes([0.0, 0.02, 0.30, 0.90]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 1.0, '(a) what each score rewards', fontsize=7, va='top')
    boxes = [('moved pins only\n' + r'$\sum_k 1[Y_k{=}1](1-p_k)^2$', 'best $p_k{=}1$:\n"all move"', 0.62),
             ('stayed pins only\n' + r'$\sum_k 1[Y_k{=}0]\,p_k^2$', 'best $p_k{=}0$:\n"none move"', 0.34),
             ('all pins (Brier)\n' + r'$\sum_k (p_k - Y_k)^2$', r'best $p_k{=}\pi_k$:' + '\ntrue prob.', 0.06)]
    for i, (l, r, y) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((0.0, y), 0.58, 0.22, boxstyle='square,pad=0.0', fc='0.85' if i == 2 else 'white',
                                    ec='black', lw=0.6))
        ax.text(0.29, y + 0.11, l, ha='center', va='center', fontsize=6)
        ax.annotate('', xy=(0.68, y + 0.11), xytext=(0.59, y + 0.11), arrowprops=dict(arrowstyle='->', color='black', lw=0.6))
        ax.text(0.70, y + 0.11, r, ha='left', va='center', fontsize=6)
    # (b)
    ax = fig.add_axes([0.435, 0.13, 0.165, 0.72])
    R = ranks(8); xs = [0, 1, 2]
    for key, lab in POSE:
        ys = [R[sc][key] for sc, _ in SCORES]
        bold = key in ('FROZEN', 'STEPB2M')
        ax.plot(xs, ys, color='black' if bold else '0.7', lw=1.5 if bold else 0.7, ls='--' if key == 'STEPB2M' else '-',
                marker='o', ms=3 if bold else 2, zorder=3 if bold else 2)
        ax.text(-0.1, ys[0], lab, ha='right', va='center', fontsize=5.5, color='black' if bold else '0.4')
        ax.text(2.1, ys[2], lab, ha='left', va='center', fontsize=5.5, color='black' if bold else '0.4')
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l in SCORES], fontsize=6); ax.set_ylim(9.6, 0.4)
    ax.set_yticks([]); ax.set_xlim(-0.15, 2.15)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.set_title('(b) rank at +8, moved (top = best)', fontsize=7, loc='left', x=-0.55)
    # (c)
    ax = fig.add_axes([0.765, 0.21, 0.225, 0.64])
    names, qs, V, note = video_p0()
    face = {'READOUT-REAL': '0.75', 'VIDEO-1.3B_s0-1': 'white', 'VIDEO-14B_s0-1': 'white'}
    hatch = {'READOUT-REAL': '', 'VIDEO-1.3B_s0-1': '.....', 'VIDEO-14B_s0-1': '//////'}
    short = {'READOUT-REAL': 'real frames', 'VIDEO-1.3B_s0-1': 'VACE-1.3B', 'VIDEO-14B_s0-1': 'VACE-14B'}
    xl = ['moved pins:\ncalled\nmoved', 'stayed pins:\ncalled\nmoved', 'all pins:\nmoved\nBrier']
    w = 0.26
    for j, (n, _) in enumerate(names):
        for i, (q, _) in enumerate(qs):
            m, lo, hi = V[(q, n)]
            ax.bar(i + (j - 1) * w, m, w, color=face[n], hatch=hatch[n], edgecolor='black', lw=0.5,
                   label=short[n] if i == 0 else None)
            ax.errorbar(i + (j - 1) * w, m, yerr=[[m - lo], [hi - m]], color='black', capsize=1.2, lw=0.6)
    ax.set_xticks(range(len(qs))); ax.set_xticklabels(xl, fontsize=5.5); ax.set_ylim(0, 1.0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc='upper right', handlelength=1.2, labelspacing=0.25, bbox_to_anchor=(1.02, 1.05))
    ax.set_title('(c) +0, through the read-out', fontsize=7, loc='left')
    for ext in ('png', 'pdf'):
        fig.savefig(OO + '/report/figp_rank.' + ext, dpi=300)
    print('wrote report/figp_rank.png/.pdf;', note)


if __name__ == '__main__':
    main()
