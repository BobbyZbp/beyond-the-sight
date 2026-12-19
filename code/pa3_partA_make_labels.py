"""Card PA3 part A: turn the scratch labels (position in the shuffled order | label | note) into
probes/final_audit/labels_partA_blind.csv (sheet, label, note). Reads ONLY partA_order.txt and the scratch file
(never the index). Validates: 582 unique ids, each once, labels in the four classes."""
import csv
from pathlib import Path

D = Path('/pscratch/sd/b/bobby/rfr_b/oov2/probes/final_audit')
order = [l.strip() for l in open(D / 'partA_order.txt') if l.strip()]
rows = [l.rstrip('\n').split('|') for l in open(D / 'scratch_partA_labels.txt') if l.strip()]
assert len(order) == 582 and len(set(order)) == 582
pos = {int(r[0]): (r[1], r[2]) for r in rows}
assert sorted(pos) == list(range(1, 583)), 'positions'
OK = {'STAYED', 'MOVED', 'GONE_ALTERED', 'UNSURE'}
assert all(v[0] in OK for v in pos.values())
assert all(v[1] for k, v in pos.items() if v[0] in ('MOVED', 'GONE_ALTERED', 'UNSURE'))
out = D / 'labels_partA_blind.csv'
with open(out, 'x', newline='') as fh:
    w = csv.writer(fh); w.writerow(['sheet', 'label', 'note'])
    for i, sid in enumerate(order, 1):
        w.writerow([sid, pos[i][0], pos[i][1]])
print('written', out, len(order))
