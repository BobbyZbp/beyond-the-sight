"""Card PA3 part A: scratch second-pass labels (position | knocked | n_lying | frame | note) ->
probes/final_audit/pass2_partA_blind.csv (clip, knocked, n_lying, frame, note). Reads ONLY partA_clip_order.txt and
the scratch file (never the clip index)."""
import csv
from pathlib import Path

D = Path('/pscratch/sd/b/bobby/rfr_b/oov2/probes/final_audit')
order = [l.strip() for l in open(D / 'partA_clip_order.txt') if l.strip()]
rows = [l.rstrip('\n').split('|') for l in open(D / 'scratch_partA_pass2.txt') if l.strip()]
assert len(order) == 69 and len(set(order)) == 69
pos = {int(r[0]): r[1:] for r in rows}
assert sorted(pos) == list(range(1, 70))
assert all(v[0] in ('yes', 'no', 'cannot tell') for v in pos.values())
assert all(v[2] in ('plausible photo', 'minor artefacts', 'broken', 'computer render') for v in pos.values())
with open(D / 'pass2_partA_blind.csv', 'x', newline='') as fh:
    w = csv.writer(fh); w.writerow(['clip', 'knocked', 'n_lying', 'frame', 'note'])
    for i, cid in enumerate(order, 1):
        v = pos[i]; w.writerow([cid, v[0], int(v[1]), v[2], v[3] if len(v) > 3 else ''])
print('written', len(order))
