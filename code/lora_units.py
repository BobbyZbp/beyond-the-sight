"""Stage LoRA evaluation units for one held-out fold (methods/d_lora.md). Session B, 2026-12-10.
    python lora_units.py --fold K --points 0,8 --seeds 0,1 --queue jobs/run_lora/fK/queue/main [--order 20] [--check]
Held-out dev recordings = recordings of fold K (folds_by_layout_177_minimal.json) that are in the dev set at that point
(e3_curve.seen_items). Unit = e3_curve.clip_spec(point, scene) + seed + lora (fK/adapter/final) + row LORA_fK.
--check: write nothing; print the counts and compare with an existing queue (todo + claimed + done).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_curve as E  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, required=True); ap.add_argument('--points', default='0,8'); ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--queue', required=True); ap.add_argument('--order', type=int, default=20); ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    f = json.load(open(FOLDS))['fold']
    ho = {s for s, v in f.items() if int(v) == a.fold}
    run = '%s/jobs/run_lora/f%d' % (OO, a.fold)
    units, recs = {}, set()
    for p in [int(x) for x in a.points.split(',')]:
        for s in sorted(set(E.seen_items(p)) & ho):
            recs.add(s)
            for sd in [int(x) for x in a.seeds.split(',')]:
                u = dict(E.clip_spec(p, s), seed=sd, lora=run + '/adapter/final', row='LORA_f%d' % a.fold)
                units['%02d_lora_f%d_p%d_s%d_%s.json' % (a.order, a.fold, p, sd, s.split('/')[-1])] = u
    print('fold', a.fold, 'held-out dev recordings', len(recs), 'units', len(units))
    q = Path(a.queue)
    if a.check:
        have = {}
        for sub in ('todo', 'claimed', 'done'):
            for x in (q / sub).rglob('*.json') if (q / sub).exists() else []:
                have[x.name] = json.load(open(x))
        same = sum(1 for k, v in units.items() if k in have and have[k] == v)
        print('existing units', len(have), 'identical', same, 'missing', len(set(units) - set(have)), 'extra', len(set(have) - set(units)))
        return
    (q / 'todo').mkdir(parents=True, exist_ok=True)
    Path(run).mkdir(parents=True, exist_ok=True)
    hf = Path(run) / 'heldout_dev_recordings.txt'
    if not hf.exists():
        hf.write_text('\n'.join(sorted(recs)) + '\n')
    for k, v in units.items():
        (q / 'todo' / k).write_text(json.dumps(v))


main()
