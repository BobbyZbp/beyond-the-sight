"""Stage the GPU clip units of the "Does it overfit?" tests (overfit/STEP1_DESIGN.md; Bobby GO 2026-12-12 00:30 ET). Session B.
    python ovf_units.py --queue jobs/run_ovf/queue/main [--check]
Writes the fixed recording draws to overfit/draws.json first (numpy default_rng(0), drawn before any clip).
T2  : fold K adapter on 26 of its OWN training recordings that are scored dev recordings at all three points; seeds 0-2; +0/+2/+8.
T4c : fold-0 adapter on cube_stacks DEV units (same specs and prompt as run_cube seed-0 units); seeds 0-2; +0 and +8.
T5  : fold-0 adapter and base, fold 0's held-out dev recordings + the T2 fold-0 training draw; +0; seeds 0-2; edits mirror, static.
Unit files are grouped by adapter (file-name order = claim order) so each worker reloads the model rarely.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ovf_curve as E  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
AD = OO + '/jobs/run_lora/f%d/adapter/final'
SEEDS = (0, 1, 2)
N_TRAIN_DRAW = 26


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--queue', required=True); ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    fold = {s: int(v) for s, v in json.load(open(FOLDS))['fold'].items()}
    dev = set(E.seen_items(0)) & set(E.seen_items(2)) & set(E.seen_items(8))
    rng = np.random.default_rng(0)
    draws = {'rule': 'overfit/STEP1_DESIGN.md T2: per fold, 26 of the adapter training recordings that are dev recordings at '
                     '+0, +2 and +8; numpy default_rng(0), folds in order 0..4, np.sort then rng.choice without replacement',
             'dev_all_points': len(dev), 'train_draw': {}, 'heldout': {}}
    for K in range(5):
        tr = set(open(OO + '/jobs/run_lora/f%d/adapter/train_scenes.txt' % K).read().split())
        pool = np.array(sorted(tr & dev))
        pick = sorted(rng.choice(pool, N_TRAIN_DRAW, replace=False).tolist())
        assert all(fold[s] != K for s in pick)
        draws['train_draw'][K] = pick
        draws['heldout'][K] = sorted(s for s in dev if fold[s] == K)
    units = {}
    # T2 (order 20+K, first: primary test; fold 0 first since T5 needs its +0 clips): adapter K on its own training recordings
    for K in range(5):
        for p in (0, 2, 8):
            items = E.seen_items(p)
            for s in draws['train_draw'][K]:
                assert s in items
                for sd in SEEDS:
                    units['2%d_t2_f%d_p%d_s%d_%s.json' % (K, K, p, sd, s.split('/')[-1])] = dict(
                        E.clip_spec(p, s), seed=sd, lora=AD % K, row='T2_LORA_f%d' % K)
    # T4c (order 39, with the fold-0 adapter group): cube DEV specs from run_cube seed-0 units
    cube = sorted(glob.glob(OO + '/jobs/run_cube/queue/main/done/30_p*_s0.json'))
    for f in cube:
        u = json.load(open(f))
        assert u['row'] == 'CUBE' and u['scene'].startswith('cube_stacks/train/') and u['point'] in (0, 8)
        for sd in SEEDS:
            v = dict(u, seed=sd, lora=AD % 0, row='T4C_LORA_f0')
            units['39_t4c_p%d_s%d_%s.json' % (u['point'], sd, u['scene'].split('/')[-1])] = v
    # T5 (orders 38 = with fold-0 adapter, 37 = base): fold 0 held-out + fold-0 training draw, +0, both edits
    t5 = sorted(set(draws['heldout'][0]) | set(draws['train_draw'][0]))
    draws['t5_recordings'] = t5
    for s in t5:
        spec = E.clip_spec(0, s)
        for ed in ('mirror', 'static'):
            for sd in SEEDS:
                units['38_t5_%s_lora_s%d_%s.json' % (ed, sd, s.split('/')[-1])] = dict(spec, seed=sd, lora=AD % 0, edit=ed,
                                                                                       row='T5_%s_LORA_f0' % ed.upper())
                units['37_t5_%s_base_s%d_%s.json' % (ed, sd, s.split('/')[-1])] = dict(spec, seed=sd, edit=ed, row='T5_%s_BASE' % ed.upper())
    count = {}
    for k in units:
        count[k[:6]] = count.get(k[:6], 0) + 1
    print('units', len(units), dict(sorted(count.items())), 'cube specs', len(cube), 't5 recordings', len(t5))
    if a.check:
        return
    Path(OO + '/overfit').mkdir(exist_ok=True)
    dp = Path(OO + '/overfit/draws.json')
    if dp.exists():
        old = json.load(open(dp))
        assert old['train_draw'] == {str(k): v for k, v in draws['train_draw'].items()} or old['train_draw'] == draws['train_draw'], 'draw changed'
    else:
        dp.write_text(json.dumps(draws, indent=1))
    q = Path(a.queue) / 'todo'; q.mkdir(parents=True, exist_ok=True)
    n = 0
    for k, u in units.items():
        if not any((Path(a.queue) / sub / k).exists() for sub in ('todo', 'done')) and not list((Path(a.queue) / 'claimed').rglob(k)):
            tmp = q / (k + '.tmp'); tmp.write_text(json.dumps(u)); os.rename(tmp, q / k); n += 1
    print('staged', n, 'new units in', q)


if __name__ == '__main__':
    main()
