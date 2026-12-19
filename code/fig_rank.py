"""fig_rank (paper Section 2; session B, 2026-12-10): plain schematic, greys, panels (a)(b)(c).
(a) the proposition: which forecast each score rewards (movers-only -> "everything moves", stayed-only -> "nothing moves",
    all objects -> the true probability).
(b) rank of the nine pose rows at +8 under the three scores (tables/rank_reversal.csv; ranks recomputed among the pose rows, the
    video row is left out of the ranking as in the text because its Brier includes the read-out's own error).
(c) +0, video through the read-out: share of really-moved pins called moved (higher is better), share of stayed pins called
    moved (lower is better) and all-pin moved Brier (lower is better), for the read-out on the real frames, VACE-1.3B and VACE-14B.
    Source: tables/rank_14b_p0.csv (all 126 dev recordings, seeds 0-1; the 32-recording version is logs/fig_rank_before_126_b.py.txt).
    python fig_rank.py -> report/fig_rank.png, report/fig_rank.pdf
"""
import csv
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
POSE = [('FROZEN', 'persistence'), ('STEPB2M', 'learned sim.'), ('A0', 'physics (A0)'), ('T-PLATT', 'A0 + Platt'),
        ('CLIMRANK', 'climatology'), ('EGB-T_s0', 'EGB-T'), ('EGB-L_s0', 'EGB-L'), ('CMR-T_s0', 'CMR-T'), ('CMR-L_s0', 'CMR-L')]
SCORES = [('movers_only', 'movers\nonly'), ('stayed_only', 'stayed\nonly'), ('all_object', 'all\nobjects')]


def ranks(point):
    rows = list(csv.DictReader(open(OO + '/tables/rank_reversal.csv')))
    out = {}
    for sc, _ in SCORES:
        m = {r['row']: float(r['mean']) for r in rows if r['point'] == str(point) and r['score'] == sc and r['row'] in dict(POSE)}
        order = sorted(m, key=lambda k: m[k])
        out[sc] = {k: order.index(k) + 1 for k in m}
    return out


def video_p0():
    """+0 row on all 126 dev recordings (report/w14b_full_p0_rule.md): tables/rank_14b_p0.csv (per-row means, bootstrap CIs)."""
    src = OO + '/tables/rank_14b_p0.csv'
    rows = list(csv.DictReader(open(src)))
    get = lambda q, row: next((float(r['mean']), float(r['ci_lo']), float(r['ci_hi'])) for r in rows if r['score'] == q and r['row'] == row)
    names = [('READOUT-REAL', 'read-out on real frames'), ('VIDEO-1.3B_s0-1', 'VACE-1.3B'), ('VIDEO-14B_s0-1', 'VACE-14B')]
    qs = [('recall_moved (movers-only)', 'really moved:\ncalled moved\n(higher better)'), ('call_rate_on_stayed', 'stayed:\ncalled moved\n(lower better)'),
          ('brier_all_object', 'all pins:\nmoved Brier\n(lower better)')]
    return names, qs, {(q, n): get(q, n) for q, _ in qs for n, _ in names}, '126 dev recordings, seeds 0-1; tables/rank_14b_p0.csv'


def main():
    fig = plt.figure(figsize=(13.5, 4.6))
    # (a)
    ax = fig.add_axes([0.01, 0.08, 0.27, 0.82]); ax.axis('off'); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.0, 1.0, '(a) what each score rewards', fontsize=11, va='top')
    boxes = [('score over pins that moved\n' + r'$\sum_k 1[Y_k{=}1](1-p_k)^2$', 'best: $p_k = 1$\n"everything moves"', 0.70),
             ('score over pins that stayed\n' + r'$\sum_k 1[Y_k{=}0]\,p_k^2$', 'best: $p_k = 0$\n"nothing moves"', 0.42),
             ('score over all pins (Brier)\n' + r'$\sum_k (p_k - Y_k)^2$', r'best: $p_k = \pi_k$' + '\n(the true probability)', 0.14)]
    for i, (l, r, y) in enumerate(boxes):
        fc = '0.85' if i == 2 else 'white'
        ax.add_patch(FancyBboxPatch((0.0, y), 0.52, 0.19, boxstyle='square,pad=0.0', fc=fc, ec='black'))
        ax.text(0.26, y + 0.095, l, ha='center', va='center', fontsize=8.5)
        ax.annotate('', xy=(0.64, y + 0.095), xytext=(0.53, y + 0.095), arrowprops=dict(arrowstyle='->', color='black'))
        ax.text(0.66, y + 0.095, r, ha='left', va='center', fontsize=8.5)
    # (b)
    ax = fig.add_axes([0.385, 0.12, 0.22, 0.72])
    R = ranks(8); xs = [0, 1, 2]
    for key, lab in POSE:
        ys = [R[sc][key] for sc, _ in SCORES]
        bold = key in ('FROZEN', 'STEPB2M')
        ax.plot(xs, ys, color='black' if bold else '0.7', lw=2.2 if bold else 1.0, ls='--' if key == 'STEPB2M' else '-',
                marker='o', ms=5 if bold else 3.5, zorder=3 if bold else 2)
        ax.text(-0.08, ys[0], lab, ha='right', va='center', fontsize=8, color='black' if bold else '0.45')
        ax.text(2.08, ys[2], lab, ha='left', va='center', fontsize=8, color='black' if bold else '0.45')
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l in SCORES], fontsize=9); ax.set_ylim(9.6, 0.4)
    ax.set_yticks([]); ax.set_xlim(-0.15, 2.15)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.set_title('(b) rank of the pose rows at +8 (moved; top = best)', fontsize=11, loc='left', x=-0.42)
    # (c)
    ax = fig.add_axes([0.72, 0.2, 0.27, 0.64])
    names, qs, V, note = video_p0()
    face = {'READOUT-REAL': '0.75', 'VIDEO-1.3B_s0-1': 'white', 'VIDEO-14B_s0-1': 'white'}
    hatch = {'READOUT-REAL': '', 'VIDEO-1.3B_s0-1': '....', 'VIDEO-14B_s0-1': '////'}
    w = 0.26
    for j, (n, lab) in enumerate(names):
        for i, (q, _) in enumerate(qs):
            m, lo, hi = V[(q, n)]
            ax.bar(i + (j - 1) * w, m, w, color=face[n], hatch=hatch[n], edgecolor='black', label=lab if i == 0 else None)
            ax.errorbar(i + (j - 1) * w, m, yerr=[[m - lo], [hi - m]], color='black', capsize=2, lw=0.8)
            ax.text(i + (j - 1) * w, hi + 0.02, '%.2f' % m, ha='center', fontsize=7)
    ax.set_xticks(range(len(qs))); ax.set_xticklabels([l for _, l in qs], fontsize=7.5); ax.set_ylim(0, 1.0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc='upper right')
    ax.set_title('(c) +0, video through the read-out', fontsize=11, loc='left')
    fig.text(0.01, 0.01, 'Dev set, EXPLORATORY. (b): tables/rank_reversal.csv (126 recordings; video left out of the ranking). '
             '(c): ' + note + '. 95 % CIs: bootstrap over recordings.', fontsize=7.5)
    for ext in ('png', 'pdf'):
        fig.savefig(OO + '/report/fig_rank.' + ext, dpi=150)
    print('wrote report/fig_rank.png/.pdf;', note)


if __name__ == '__main__':
    main()
