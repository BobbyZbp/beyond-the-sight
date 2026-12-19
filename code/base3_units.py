"""Card BL1 (builder): stage the GPU units of a base3 row (decision.md C20). Login node, CPU only. Never overwrites a unit file.
    python base3_units.py --row VACE14B|WANI2V14B|COGVX5BI2V [--root DIR] [--out DIR] [--only-idx 0,1,2,4] [--check]
Units: the 126 dev recordings (sorted T3/readout_real.json "frames") x the row's points (C20: +0, +2; VACE14B: +2 only, +0 reused)
x seeds 0, 1. Tier of dev index i: tier4 if i % 4 == 0, tier2 if i % 2 == 0, else tier1 (base3_lib). Writes ROOT/row.json (row,
model, clip tree, reused trees, points, seeds, look frames, counts per tier, recordings whose read-out frame lies outside the clip)
and ROOT/first_unit.json (the unit whose clip decides the speed rule: first file of tier4 in name order).
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base3_lib as L  # noqa: E402

MODULES = {'VACE14B': 'base3_vace14b', 'WANI2V14B': 'base3_wani2v14b', 'COGVX5BI2V': 'base3_cogvx5bi2v'}
SEEDS = (0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--row', required=True, choices=sorted(MODULES)); ap.add_argument('--root', default=''); ap.add_argument('--out', default='')
    ap.add_argument('--only-idx', default='', help='test hook: comma list of dev indices'); ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    M = importlib.import_module(MODULES[a.row])
    root = Path(a.root or (L.RUN3 + '/' + a.row)); out = a.out or str(root / 'clips')
    dev = L.dev_list()
    idx = [int(x) for x in a.only_idx.split(',')] if a.only_idx else list(range(len(dev)))
    units = {q: {} for q in L.TIERS}
    not_covered = []
    for i in idx:
        s = dev[i]
        for p in M.POINTS:
            for seed in SEEDS:
                u = dict(M.spec(p, s, seed), dev_index=i, tier=L.tier_of(i))
                if not u['covers_t_return']:
                    not_covered.append('%s +%d' % (s, p))
                units[L.tier_of(i)][L.unit_name(i, p, seed, s)] = u
    counts = {q: len(v) for q, v in units.items()}
    first = sorted(units['tier4'])[0]
    print(a.row, 'units per tier', counts, 'total', sum(counts.values()), '| first unit', first, '| read-out frame outside the clip:',
          sorted(set(not_covered)) or 'none')
    if not a.only_idx:
        assert sum(counts.values()) == 126 * len(M.POINTS) * len(SEEDS)
    if a.check:
        return
    root.mkdir(parents=True, exist_ok=True)
    row = dict(row=a.row, module='code/%s.py' % MODULES[a.row], model=M.MODEL_ID, revision=M.REVISION, out=out,
               reuse={str(k): v for k, v in M.REUSE.items()}, points=list(M.POINTS), seeds=list(SEEDS), look_frames=M.LOOK,
               model_fps=M.FPS, prompt=L.PROMPT, units_per_tier=counts, recordings=len(idx),
               readout_frame_outside_clip=sorted(set(not_covered)), written_by='code/base3_units.py (card BL1)')
    if (root / 'row.json').exists():
        old = json.loads((root / 'row.json').read_text())
        assert {k: old.get(k) for k in ('row', 'model', 'revision', 'out', 'points', 'seeds')} == \
               {k: row[k] for k in ('row', 'model', 'revision', 'out', 'points', 'seeds')}, 'row.json differs; refusing'
    else:
        (root / 'row.json').write_text(json.dumps(row, indent=1))
    L.write_json_x(root / 'first_unit.json', dict(unit=first, tier='tier4', spec=units['tier4'][first]))
    for q, us in units.items():
        qd = root / 'queue' / q; (qd / 'todo').mkdir(parents=True, exist_ok=True)
        n = 0
        for k, u in sorted(us.items()):
            if (qd / 'todo' / k).exists() or (qd / 'done' / k).exists() or ((qd / 'claimed').exists() and list((qd / 'claimed').glob('*/' + k))):
                continue
            tmp = qd / 'todo' / (k + '.tmp'); tmp.write_text(json.dumps(u)); os.rename(tmp, qd / 'todo' / k); n += 1
        print('staged', n, 'new units in', qd / 'todo')


if __name__ == '__main__':
    main()
