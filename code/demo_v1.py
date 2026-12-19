"""v1 demo panels: 3 TRAIN dev scenes at look +8, camera A at the return frame. Columns: (a) real frame, (b) plain VACE-1.3B sample
(seed 0), (c) LORA-OOV sample (seed 0, the adapter that held this recording out), (d) physics teacher (A0) typical member, (e) EGB-T
typical member. Scenes and members were fixed by code/demo.py (rule in its header) before any video existed. Under each video
frame: how many of the scene's survivor pins the read-out calls moved, summed over pins of the share of seeds 0-2 (from
T3/video_s012_p8.json and T3/lora_full_f*_p8.json). Nothing here decides anything.
    python demo_v1.py  ->  report/v1/fig_demo.{pdf,png}"""
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
EX = '/pscratch/sd/b/bobby/rfr_b/deps/viz/export3d_corrected'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
SC = ['00151', '00001', '00233']


def crop(im):
    a = np.array(im)[..., :3]
    return a[:, (a.shape[1] - 640) // 2:(a.shape[1] - 640) // 2 + 640] if a.shape[1] > 640 else a


def main():
    rep = json.load(open(OO + '/demo/demo_jobs.json'))
    fold = json.load(open(FOLDS))['fold']
    vb = json.load(open(OO + '/T3/video_s012_p8.json'))
    fig, axs = plt.subplots(3, 5, figsize=(13.6, 6.6))
    cols = ['(a) real frame at return', '(b) plain video model', '(c) fine-tuned (LORA-OOV)', '(d) physics filter sample', '(e) EGB sample']
    for r, sc in enumerate(SC):
        s = 'bowling/train/scene_' + sc; v = rep[sc]; K = int(fold[s]); d = s.replace('/', '__')
        vl = json.load(open(OO + '/T3/lora_full_f%d_p8.json' % K))
        surv = [k for k, x in v['pins'].items() if x['split'] == 'undecided']
        nsurv_real = sum(v['pins'][k]['real'] for k in surv)
        pics = [EX + '/scene_%s/frames/%s_%05d.jpg' % (sc, v['camera'], v['t_return']),
                OO + '/jobs/run_video/clips/p8/%s/seed0/readout_frame.png' % d,
                OO + '/jobs/run_lora/f%d/clips_LORA_f%d/p8/%s/seed0/readout_frame.png' % (K, K, d),
                OO + '/demo/%s/pics/A0.png' % sc, OO + '/demo/%s/pics/EGB-T.png' % sc]
        for c, f in enumerate(pics):
            ax = axs[r, c]; ax.set_xticks([]); ax.set_yticks([])
            assert os.path.exists(f), f
            ax.imshow(crop(Image.open(f)))
            if r == 0:
                ax.set_title(cols[c], fontsize=9.5)
            if c == 0:
                ax.set_ylabel('recording %s' % sc, fontsize=9)
                ax.set_xlabel('%d survivor pins; %d really moved' % (len(surv), nsurv_real), fontsize=7.5)
            if c in (1, 2):
                P = (vb if c == 1 else vl)['p']
                got = [P['%s|%s' % (s, k)] for k in surv if '%s|%s' % (s, k) in P]
                ax.set_xlabel('read-out: %.1f of %d survivor pins called moved (seeds 0-2)' % (sum(got), len(got)), fontsize=7.5)
            if c in (3, 4):
                m = v['A0' if c == 3 else 'EGB-T']
                ax.set_xlabel('typical member: %d survivor pin(s) moved' % m['survivors_moved_in_member'], fontsize=7.5)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(OO + '/report/v1/fig_demo.' + ext, dpi=170)
    print('wrote report/v1/fig_demo.pdf/.png')


main()
