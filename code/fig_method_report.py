#!/usr/bin/env python
"""Method figure of the course and extended reports (cards W1, W4, W5; METHOD ORDER of 12:10 ET, decision C48).
One schematic of the pipeline "Beyond the Sight": input (look frames) on the left, four stages (a) Perceive, (b) Imagine,
(c) Select (the learned part), (d) Render, output (K = 4 futures: trajectories during the look-away and the view at return)
on the right. Appearance repair of the return view was tested and not adopted (decision C55, card W6): drawn greyed and dashed,
"tested, not adopted", with no arrow into it. Plain schematic style; contains no measured number.
Usage: python fig_method_report.py OUTDIR [EXTRA_OUTDIR]  -> fig_method.pdf/.png in OUTDIR (and method_figure.pdf/.png in
EXTRA_OUTDIR, the demo kit's standalone copy).
"""
import os, sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavuserif'})
GREY, BLUE, PALE, DARK = '#e6e6e6', '#dbe8f5', '#f4f4f4', '#1f4e8c'
FS_TITLE, FS_BODY = 8.4, 7.0


def box(ax, x, y, w, h, fc='white', ls='-', lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0', fc=fc, ec='black', lw=lw, ls=ls))


def arrow(ax, x0, y0, x1, y1, lw=0.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, lw=lw, color='black'))


def frame_icon(ax, x, y, w, h, down=(), z=1):
    """A small camera frame with five pins; the pins in `down` are drawn lying. z orders stacked frames."""
    ax.add_patch(Rectangle((x, y), w, h, fc=PALE, ec='black', lw=0.6, zorder=2 * z))
    for i, px in enumerate(np.linspace(x + 0.2 * w, x + 0.8 * w, 5)):
        if i in down:
            ax.plot([px - 0.035 * w, px + 0.045 * w], [y + 0.2 * h, y + 0.2 * h], color='black', lw=2.0,
                    solid_capstyle='butt', zorder=2 * z + 1)
        else:
            ax.plot([px, px], [y + 0.2 * h, y + 0.6 * h], color='black', lw=1.6, solid_capstyle='butt', zorder=2 * z + 1)


def fan(ax, x0, y0, n, rng, color, lw):
    t = np.linspace(0, 1, 30)
    for _ in range(n):
        a = rng.uniform(-5.5, 5.5)
        ax.plot(x0 + 12.0 * t, y0 + a * t ** 1.6, color=color, lw=lw)


def main(out, extra=None):
    fig = plt.figure(figsize=(7.0, 2.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis('off')
    rng = np.random.default_rng(0)

    ax.text(5.4, 33.0, 'input', ha='center', fontsize=FS_TITLE, style='italic')
    for k in range(3):
        frame_icon(ax, 0.6 + 0.9 * k, 18.6 - 1.2 * k, 7.6, 6.0, z=k + 1)
    ax.text(5.4, 13.4, 'look frames\n(before the\ncamera turns\naway)', ha='center', va='top', fontsize=FS_BODY)

    X, W, Y0, H = [12.5, 30.0, 47.5, 65.0], 16.0, 2.0, 29.0
    for x, t, fc in zip(X, ['(a) Perceive', '(b) Imagine', '(c) Select', '(d) Render'], ['white', 'white', BLUE, 'white']):
        box(ax, x, Y0, W, H, fc=fc)
        ax.text(x + W / 2, 33.0, t, ha='center', fontsize=FS_TITLE, weight='bold')

    cx = X[0] + W / 2                                       # (a) a particle set per object
    for ox in (-4.5, 0.0, 4.5):
        p = rng.normal(0, 0.9, size=(14, 2))
        ax.scatter(cx + ox + p[:, 0], 23.5 + p[:, 1], s=2.2, color='black')
    ax.text(cx, 17.5, 'particle filter:\npose and motion\nof each object,\nas a set of\nparticles', ha='center', va='top',
            fontsize=FS_BODY)

    fan(ax, X[1] + 2.0, 23.5, 11, rng, 'black', 0.45)       # (b) trajectories
    ax.text(X[1] + W / 2, 17.5, 'physics rolls\nevery particle\nforward while the\ncamera is away:\ncandidate futures\nwith trajectories',
            ha='center', va='top', fontsize=FS_BODY)

    fan(ax, X[2] + 2.0, 23.5, 11, rng, '#a0a0a0', 0.4)       # (c) gate keeps four
    t = np.linspace(0, 1, 30)
    for a in (-4.4, -1.3, 2.0, 4.8):
        ax.plot(X[2] + 2.0 + 12.0 * t, 23.5 + a * t ** 1.6, color=DARK, lw=1.4)
    ax.text(X[2] + W / 2, 17.5, 'the learned part:\na gate scores, for\neach object, stays\nor moves; keep the\nK = 4 most probable\ndistinct outcomes',
            ha='center', va='top', fontsize=FS_BODY)

    box(ax, X[3] + 1.2, 19.4, W - 2.4, 9.6, fc=GREY)          # (d) scene memory, then dashed repair
    ax.text(X[3] + W / 2, 24.2, 'scene memory\nmoves the objects\nalong the chosen\ntrajectories', ha='center', va='center',
            fontsize=FS_BODY)
    # card W6 (decision C55): the appearance repair was tested and not adopted; kept greyed, with no arrow into the output
    ax.add_patch(FancyBboxPatch((X[3] + 1.2, 3.6), W - 2.4, 10.4, boxstyle='square,pad=0', fc='white', ec='#a0a0a0',
                                lw=0.8, ls='--'))
    ax.text(X[3] + W / 2, 8.8, 'repair of the\nreturn view by\na video model:\ntested,\nnot adopted', ha='center',
            va='center', fontsize=FS_BODY, color='#909090')

    arrow(ax, 9.4, 19.0, X[0], 19.0)
    for i in range(3):
        arrow(ax, X[i] + W, 19.0, X[i + 1], 19.0)
    arrow(ax, X[3] + W, 19.0, 84.0, 19.0)

    ax.text(92.0, 33.0, 'output', ha='center', fontsize=FS_TITLE, style='italic')
    downs = [(1, 2), (2,), (1, 2, 3), ()]
    for k in range(4):
        y = 26.2 - 6.6 * k
        ax.plot([84.6, 90.2], [y + 2.3, y + 2.3 + (k - 1.5) * 0.8], color=DARK, lw=1.2)
        frame_icon(ax, 90.8, y, 8.4, 5.0, down=downs[k])
    ax.text(91.6, 4.2, 'K = 4 futures:\npath while away,\nview at return', ha='center', va='top', fontsize=FS_BODY - 0.3)

    os.makedirs(out, exist_ok=True)
    meta = {'Creator': None, 'Producer': None, 'CreationDate': None}
    fig.savefig(os.path.join(out, 'fig_method.pdf'), metadata=meta, bbox_inches='tight')
    fig.savefig(os.path.join(out, 'fig_method.png'), dpi=250, bbox_inches='tight')
    if extra:
        fig.savefig(os.path.join(extra, 'method_figure.pdf'), metadata=meta, bbox_inches='tight')
        fig.savefig(os.path.join(extra, 'method_figure.png'), dpi=250, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/pscratch/sd/b/bobby/rfr_b/oov2/report/common',
         sys.argv[2] if len(sys.argv) > 2 else None)
