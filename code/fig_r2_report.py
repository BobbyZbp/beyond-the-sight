#!/usr/bin/env python
"""Card W7, result R2 ("one of its futures is the real one"): coverage at K = 4 at +0 and +2 from tables/R2_coverage.csv
(scorer S4; verified in decision C57 / C57a). Like-for-like first, all through pictures and the same read-out: our method
(futures 1-4 rendered by the scene memory) against the base video model and LTX-Video, each with four seeds. Then state-level
rows (hatched, "state"): our method, without the gate, naive physics, rule gate. Then frozen memory (one future), the read-out's
ceiling on the real frame (one future) and the upper bound (any of the 1,000 particles).
Usage: python fig_r2_report.py OUTDIR -> OUTDIR/fig_r2.pdf and .png
"""
import csv, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'pdf.fonttype': 42})
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rulegate_switch import RULEGATE_ROW, RULEGATE_FIG_NOTE  # noqa: E402  (card W10, C58)
from report_switches import POSTFIX_EXTRA_VERIFIED  # noqa: E402  (build W16, C67a)
# (row, K, label, face colour, hatch)
BARS = [('METHOD', '4', 'our method', '#4a78b0', ''), ('BASE', '4', 'base video\nmodel', '#c0c0c0', ''),
        ('LTXV4', '4', 'LTX-Video', '#707070', ''),
        ('SYS-M', '4', 'our method\n(state)', '#a9c1de', '////'), ('SYSMW', '4', 'without gate\n(state)', 'white', '////'),
        ('NAIVE_STATE', '4', 'naive physics\n(state)', 'white', '....'),
        (RULEGATE_ROW, '4', 'rule gate%s\n(state)' % ('*' if RULEGATE_FIG_NOTE else ''), 'white',
         'xxxx'),
        ('FROZEN_VIDEO', '1', 'frozen\nmemory (1)', '#e0e0e0', ''), ('REAL', '1', 'real frame\n(ceiling, 1)', 'black', ''),
        ('UPPER_BOUND', '1000', 'upper bound\n(all particles)', '#d0d0d0', '')]

# build W16 (C67a): the post-fix rule-gate recompute is not yet verified; its bar is drawn only once it is
if not POSTFIX_EXTRA_VERIFIED:
    BARS = [b for b in BARS if b[0] != RULEGATE_ROW]
SEP2 = 6.5 if POSTFIX_EXTRA_VERIFIED else 5.5


def cov():
    out = {}
    for r in csv.DictReader(l for l in open(OO + '/tables/postfix/R2_coverage.csv') if not l.startswith('#')):
        if r['coverage']:
            out[(r['row'], r['K'], r['point'])] = (float(r['coverage']), float(r['lo']), float(r['hi']))
    return out


def main(outdir):
    c = cov()
    fig, axs = plt.subplots(2, 1, figsize=(3.35, 3.0), sharex=True, gridspec_kw={'hspace': 0.18})
    for ax, pt, tag in ((axs[0], '+0', '(a) shortest look'), (axs[1], '+2', '(b) longer look')):
        for i, (row, k, lab, fc, hatch) in enumerate(BARS):
            v, lo, hi = c[(row, k, pt)]
            ax.bar(i, v, width=0.7, color=fc, edgecolor='black', lw=0.6, hatch=hatch)
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color='grey' if fc == 'black' else 'black', lw=0.6, capsize=1.5)
        ax.axvline(2.5, color='grey', lw=0.5, ls=':')
        ax.axvline(SEP2, color='grey', lw=0.5, ls=':')
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(['0', '.5', '1'])
        ax.tick_params(labelsize=6, length=2)
        ax.set_ylabel('share of recordings\nwith a matching future', fontsize=5.8)
        ax.text(0.01, 0.97, tag, transform=ax.transAxes, va='top', fontsize=7)
    axs[0].text(1.0, 0.62, 'pictures,\nsame read-out', ha='center', fontsize=5.3, color='#404040')
    axs[0].text(4.5, 0.62, 'states', ha='center', fontsize=5.3, color='#404040')
    axs[1].set_xticks(range(len(BARS)))
    axs[1].set_xticklabels([b[2] for b in BARS], rotation=90, fontsize=5.3)
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, 'fig_r2.pdf'), metadata={'Creator': None, 'Producer': None, 'CreationDate': None},
                bbox_inches='tight')
    fig.savefig(os.path.join(outdir, 'fig_r2.png'), dpi=250, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else OO + '/report/common')
