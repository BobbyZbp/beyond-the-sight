"""RUN2 runner helper (new file, CPU): count sys_train.py training windows of a held-out fold that have a state picture at t_ret.
Uses sys_train's own candidate list and clip_frames(); (a) 3 seeded gap draws per candidate (gap ~ U{9..40}, as E_report's
replay), (b) every gap 9..40 once (exhaustive). Usage: python run2_window_cover.py --heldout 0 [--state-root R]"""
import argparse, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys_train as T
ap = argparse.ArgumentParser(); ap.add_argument('--heldout', type=int, default=0); ap.add_argument('--state-root', default=T.GT_ROOT)
a = ap.parse_args()
tr, ho = T.scenes_for(a.heldout)
cand = T.samples(tr, random.Random(0))
g = random.Random(0)
res = {}
for mode in ('draw3', 'all_gaps'):
    dr = pic = 0
    for s, cam, le, nf in cand:
        gaps = [g.randint(9, 40) for _ in range(3)] if mode == 'draw3' else range(9, 41)
        for gap in gaps:
            cf = T.clip_frames(s, cam, le, nf, gap)
            if cf is None:
                continue
            dr += 1
            pic += T.state_path(a.state_root, s, cam, cf[3]).exists()
    res[mode] = (dr, pic)
    print(mode, 'candidates', len(cand), 'drawable windows', dr, 'with picture', pic, 'share %.3f' % (pic / max(dr, 1)), flush=True)
