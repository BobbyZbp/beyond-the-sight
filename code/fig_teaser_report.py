#!/usr/bin/env python
"""Card W4 addendum 2 (decision C47): teaser figure of real frames from the demo kit (SHARE/export/final/demo_kit, read only).
Recordings: the first two of the four that the kit's rule marks for "several futures" (captions.json hero_candidates, rule C21:
dev indices 0, 30, 60, 90 -> scene_00001, scene_00061), point +0. Frame: the last frame of each column video (the return).
Columns: real return frame | base video model (VACE-1.3B, seed 0, read-out frame) | ours (scene-memory render of SYS sample 0).
The kit's header and state-level marks are cropped away; no pixel is otherwise changed.
Usage: python fig_teaser_report.py OUTDIR -> OUTDIR/fig_teaser.pdf and .png
"""
import json, os, sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

KIT = '/global/cfs/cdirs/m4999/rfr_oov2_handoff/export/final/demo_kit'
COLS = (('col1_real', 'real'), ('col3_basevideo', 'base video model'), ('col5_ours', 'ours'))
TOP, BOTTOM, LEFT, RIGHT = 38, 306, 0, 384    # crop of the kit's 412 x 384 column frames: header and mark bands only


def last_frame(path):
    cap, last = cv2.VideoCapture(path), None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        last = f
    assert last is not None, path
    return cv2.cvtColor(last[TOP:BOTTOM, LEFT:RIGHT], cv2.COLOR_BGR2RGB)


def main(out):
    cap = json.load(open(os.path.join(KIT, 'captions.json')))
    recs = cap['hero_candidates']['recordings'][:2]
    fig, axs = plt.subplots(1, 6, figsize=(6.9, 1.12), gridspec_kw={'wspace': 0.03})
    letters = 'abcdef'
    k = 0
    for rec in recs:
        for col, lab in COLS:
            ax = axs[k]
            ax.imshow(last_frame(os.path.join(KIT, rec, 'p0', col + '.mp4')))
            ax.set_axis_off()
            ax.set_title('(%s) %s' % (letters[k], lab), fontsize=6.5, family='serif', pad=2)
            k += 1
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, 'fig_teaser.pdf'), metadata={'Creator': None, 'Producer': None, 'CreationDate': None},
                bbox_inches='tight', dpi=300)
    fig.savefig(os.path.join(out, 'fig_teaser.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/pscratch/sd/b/bobby/rfr_b/oov2/report/common')
