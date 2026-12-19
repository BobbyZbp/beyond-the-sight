#!/usr/bin/env python
"""Card W7: result R1 ("it knows which objects fall"), hit rate against false-alarm rate under read-out v4 at +0 and +2.
Reads tables/R1_which_objects_fall.csv (scorer S4; verified in decision C57 / C57a). Every row scored on all 126 development
recordings: the method is its future 1 through the scene memory; the rule gate is state level (no picture yet) and drawn open;
VACE-14B at +2 has one seed. Usage: python fig_hf_report.py OUTDIR -> OUTDIR/fig_hf.pdf and .png
"""
import csv, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'pdf.fonttype': 42})
# build W16 (C65b item 1, C67 A): the post-fix development table is the result of record
SRC = '/pscratch/sd/b/bobby/rfr_b/oov2/tables/postfix/R1_which_objects_fall.csv'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rulegate_switch import RULEGATE_ROW, RULEGATE_FIG_NOTE  # noqa: E402  (card W10, C58)
from report_switches import POSTFIX_EXTRA_VERIFIED  # noqa: E402  (build W16: rule-gate point only once verified)
# (group, row) -> (label, marker, face colour)
ROWS = {
    ('ALL126', 'REAL'): ('real frames (ceiling)', '*', 'black'),
    ('ALL126', 'METHOD'): ('our method (first future)', 'o', '#4a78b0'),
    ('ALL126', 'NAIVE'): ('naive physics, our renderer', 'o', 'white'),
    ('STATE', RULEGATE_ROW): ('rule gate (state level%s)' % ('; ' + RULEGATE_FIG_NOTE if RULEGATE_FIG_NOTE else ''),
                              's', 'white'),
    ('ALL126', 'BASE'): ('base video model (VACE-1.3B)', '^', '#c0c0c0'),
    ('ALL126', 'VACE14B'): ('VACE-14B (longer look: one seed)', '^', '#707070'),
    ('ALL126', 'LTXV4'): ('LTX-Video (four seeds)', 'D', '#707070'),
    ('ALL126', 'LORA_D'): ('video model tuned, no state', 'v', '#c0c0c0'),
    ('ALL126', 'FROZEN_VIDEO'): ('frozen memory (held frame)', 'D', '#c0c0c0'),
    ('ALL126', 'P1'): ('prompt-pushed (3 prompts)', '>', '#c0c0c0'),
    ('ALL126', 'P2'): ('P2', '>', '#c0c0c0'),
    ('ALL126', 'P3'): ('P3', '>', '#c0c0c0'),
}
if not POSTFIX_EXTRA_VERIFIED:   # C67a: the post-fix rule-gate recompute is not yet verified
    ROWS.pop(('STATE', RULEGATE_ROW))


def main(out):
    data = {}
    for r in csv.DictReader(open(SRC)):
        key = (r['group'], r['row'])
        if key in ROWS and r['H3'] and r['F3']:
            data[(key, r['point'])] = (float(r['F3']), float(r['H3']))
    fig, axs = plt.subplots(1, 2, figsize=(3.35, 2.45), sharey=True, gridspec_kw={'wspace': 0.12})
    handles = {}
    for ax, pt, tag in ((axs[0], '+0', '(a) shortest look'), (axs[1], '+2', '(b) longer look')):
        ax.plot([0, 1], [0, 1], ls='--', lw=0.6, color='grey', zorder=0)
        ax.text(0.80, 0.70, "$d'=0$", fontsize=5.5, color='grey', ha='left')
        for key, (lab, mk, fc) in ROWS.items():
            if (key, pt) not in data:
                continue
            f, h = data[(key, pt)]
            handles[lab] = ax.scatter([f], [h], marker=mk, s=30 if mk == '*' else 16, facecolor=fc, edgecolor='black',
                                      lw=0.5, zorder=3)
        ax.set_xlim(-0.04, 1.02)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(['0', '.5', '1'])
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(['0', '.5', '1'])
        ax.set_xlabel('resting pins called moved', fontsize=6.3)
        ax.set_title(tag, loc='left', fontsize=7)
        ax.tick_params(labelsize=6, length=2)
    axs[0].set_ylabel('moved pins called moved', fontsize=6.3)
    labs = [v[0] for v in ROWS.values() if v[0] in handles and v[0] not in ('P2', 'P3')]
    hs = [handles[l] for l in labs]
    fig.legend(hs, labs, loc='lower center', ncol=2, fontsize=5.3, frameon=False, bbox_to_anchor=(0.5, -0.30),
               handletextpad=0.3, columnspacing=0.8)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, 'fig_hf.pdf'), metadata={'Creator': None, 'Producer': None, 'CreationDate': None},
                bbox_inches='tight')
    fig.savefig(os.path.join(out, 'fig_hf.png'), dpi=250, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/pscratch/sd/b/bobby/rfr_b/oov2/report/common')
