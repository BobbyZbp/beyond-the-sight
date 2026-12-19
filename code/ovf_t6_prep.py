"""Prepare the T6 data-size runs (overfit/STEP1_DESIGN.md): nested subsets (25 % in 50 %) of each held-out fold's training list,
numpy default_rng(1000 + K) permutation of the sorted list; the loss unit and the held-out evaluation clip units.
    python ovf_t6_prep.py --fold K --frac 25|50 --root jobs/run_ovf_t6/fK_FRAC"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ovf_curve as E  # noqa: E402
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
ap = argparse.ArgumentParser(); ap.add_argument('--fold', type=int, required=True); ap.add_argument('--frac', type=int, required=True)
ap.add_argument('--root', required=True); a = ap.parse_args()
K = a.fold
tr = sorted(open(OO + '/jobs/run_lora/f%d/adapter/train_scenes.txt' % K).read().split())
perm = np.random.default_rng(1000 + K).permutation(len(tr))
sub = sorted(tr[i] for i in perm[:int(round(len(tr) * a.frac / 100))])
root = Path(a.root); (root / 'queue/main/todo').mkdir(parents=True, exist_ok=True); (root / 'queue/loss/todo').mkdir(parents=True, exist_ok=True)
(root / 'subset_scenes.txt').write_text('\n'.join(sub) + '\n')
fold = json.load(open(FOLDS))['fold']
ho = sorted(s for s, v in fold.items() if int(v) == K)
ad = str(root.resolve() / 'adapter' / 'final')
(root / 'queue/loss/todo/10_t6loss.json').write_text(json.dumps(dict(name='T6_f%d_%d' % (K, a.frac), adapter=ad, train_scenes=sub,
                                                                        heldout_scenes=ho, n_windows=100, seed=K)))
n = 0
for p in (0, 2, 8):
    for s in sorted(set(E.seen_items(p)) & set(ho)):
        for sd in (0, 1, 2):
            f = root / 'queue/main/todo' / ('50_t6_f%d_%d_p%d_s%d_%s.json' % (K, a.frac, p, sd, s.split('/')[-1]))
            f.write_text(json.dumps(dict(E.clip_spec(p, s), seed=sd, lora=ad, row='T6_f%d_%d' % (K, a.frac)))); n += 1
print('fold', K, 'frac', a.frac, 'subset', len(sub), 'of', len(tr), 'held-out recs', len(ho), 'eval units', n)
