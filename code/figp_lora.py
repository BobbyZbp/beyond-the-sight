"""Print-size fig_lora for the 8-page paper (6.875 in wide, text >= 6 pt). Same data as code/fig_lora.py.
(a) schematic: what is trained, how it is evaluated.
(b) share of really-moved / stayed pins the read-out calls moved, plain vs LoRA; dashed: read-out on the real frames.
(c) all-pin moved Brier: plain, LoRA, strongest pose baseline.
(d) LoRA - plain all-pin moved Brier with 95 % CI per look length; dotted line at the rule's -0.01 margin (W1 at +8).
    python figp_lora.py [CSV] [OUTSTEM] [REAL]  (defaults tables/lora_full.csv, report/figp_lora, tables/lora_full_real.csv)
"""
import csv
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
POINTS = (0, 2, 8)
plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'legend.fontsize': 6, 'axes.linewidth': 0.6, 'hatch.linewidth': 0.5})


def box(ax, x, y, w, h, txt, fc='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0.0', fc=fc, ec='black', lw=0.6))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=6)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='->', color='black', lw=0.6))


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else OO + '/tables/lora_full.csv'
    stem = sys.argv[2] if len(sys.argv) > 2 else OO + '/report/figp_lora'
    REAL = sys.argv[3] if len(sys.argv) > 3 else OO + '/tables/lora_full_real.csv'
    R = list(csv.DictReader(open(src)))
    get = lambda test, k: next(r for r in R if r['test'] == test and int(r['point']) == k)
    RR = {(r['quantity'], int(r['point'])): float(r['real_frame_readout']) for r in csv.DictReader(open(REAL))}
    fig = plt.figure(figsize=(6.875, 2.35))
    # (a)
    ax = fig.add_axes([0.0, 0.02, 0.27, 0.90]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 1.0, '(a) train on 4 folds, test on the 5th', fontsize=7, va='top')
    ax.text(0.0, 0.86, 'training', fontsize=6, style='italic')
    bw, bh = 0.30, 0.22
    for x, t, fc in ((0.00, 'real clips,\n4 folds', 'white'), (0.35, 'turn-away\ncuts', 'white'),
                     (0.70, 'VACE-1.3B\n+ LoRA r32', '0.85')):
        box(ax, x, 0.60, bw, bh, t, fc)
    arrow(ax, 0.30, 0.71, 0.35, 0.71); arrow(ax, 0.65, 0.71, 0.70, 0.71)
    ax.text(0.0, 0.48, 'evaluation (unchanged)', fontsize=6, style='italic')
    for x, t, fc in ((0.00, 'held-out\nfold, look', 'white'), (0.35, 'continue\n(3 seeds)', '0.85'),
                     (0.70, 'read-out\n-> p', 'white')):
        box(ax, x, 0.22, bw, bh, t, fc)
    arrow(ax, 0.30, 0.33, 0.35, 0.33); arrow(ax, 0.65, 0.33, 0.70, 0.33); arrow(ax, 0.85, 0.60, 0.50, 0.44)
    ax.text(0.0, 0.06, 'each recording is continued by\nan adapter that never saw that recording', fontsize=6)
    # (b)
    ax = fig.add_axes([0.335, 0.17, 0.215, 0.62])
    w = 0.2
    for i, k in enumerate(POINTS):
        rc, st = get('sec_recall', k), get('sec_stayed_call', k)
        for j, (val, lab, face, hatch) in enumerate([(float(rc['mean_b']), 'plain, moved', 'white', ''),
                                                     (float(rc['mean_a']), 'LoRA, moved', '0.6', ''),
                                                     (float(st['mean_b']), 'plain, stayed', 'white', '//////'),
                                                     (float(st['mean_a']), 'LoRA, stayed', '0.6', '//////')]):
            ax.bar(i + (j - 1.5) * w, val, w, color=face, hatch=hatch, edgecolor='black', lw=0.5,
                   label=lab if i == 0 else None)
        for q, x0, lab in (('recall', i - 2 * w, 'real frames'), ('stayed_call', i, None)):
            ax.plot([x0, x0 + 2 * w], [RR[(q, k)]] * 2, color='black', lw=1.0, ls='--', zorder=3,
                    label=lab if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(['+%d' % k for k in POINTS]); ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('share called moved')
    ax.legend(frameon=False, loc='upper left', ncol=2, bbox_to_anchor=(-0.03, 1.05), handlelength=1.1, labelspacing=0.2,
              columnspacing=0.6, fontsize=5.5)
    ax.set_title('(b) read-out calls', fontsize=7, loc='left')
    # (c)
    ax = fig.add_axes([0.61, 0.17, 0.17, 0.62])
    w = 0.27
    for i, k in enumerate(POINTS):
        sb = get('sec_brier_vs_base', k)
        strong = get('W1_vs_strongest', 8) if k == 8 else get('W2_noninf', k)
        for j, (val, lab, face, hatch) in enumerate([(float(sb['mean_b']), 'plain', 'white', ''),
                                                     (float(sb['mean_a']), 'LoRA', '0.6', ''),
                                                     (float(strong['mean_b']), 'best pose row', '0.9', '....')]):
            ax.bar(i + (j - 1) * w, val, w, color=face, hatch=hatch, edgecolor='black', lw=0.5,
                   label=lab if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(['+%d' % k for k in POINTS]); ax.set_ylim(0, 0.5)
    ax.set_ylabel('all-pin moved Brier')
    ax.legend(frameon=False, loc='upper right', handlelength=1.2, labelspacing=0.25)
    ax.set_title('(c) all pins', fontsize=7, loc='left')
    # (d)
    ax = fig.add_axes([0.85, 0.17, 0.14, 0.62])
    for i, k in enumerate(POINTS):
        sb = get('sec_brier_vs_base', k)
        d, lo, hi = float(sb['diff']), float(sb['lo']), float(sb['hi'])
        ax.plot([i, i], [lo, hi], color='black', lw=0.9)
        ax.plot(i, d, 'o', color='black', ms=3)
    ax.axhline(0, color='0.5', lw=0.6)
    ax.axhline(-0.01, color='black', lw=0.6, ls=':')
    ax.text(0.5, -0.0092, '-0.01', fontsize=5.5, va='bottom', ha='center')
    ax.set_xticks(range(3)); ax.set_xticklabels(['+%d' % k for k in POINTS]); ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.05, 0.05)
    ax.set_ylabel('LoRA $-$ plain')
    ax.set_title('(d) difference', fontsize=7, loc='left')
    for a in fig.axes[1:]:
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    for ext in ('png', 'pdf'):
        fig.savefig(stem + '.' + ext, dpi=300)
    print('wrote', stem + '.png/.pdf from', src)


if __name__ == '__main__':
    main()
