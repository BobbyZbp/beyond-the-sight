"""Card PA3 part A: per-row counts, run only AFTER labels_partA_blind.csv and pass2_partA_blind.csv were hashed.
Joins the labels with partA_index.csv / partA_clip_index.csv. Prints counts only."""
import csv
from collections import Counter
from pathlib import Path

D = Path('/pscratch/sd/b/bobby/rfr_b/oov2/probes/final_audit')
idx = {r['sheet']: r for r in csv.DictReader(open(D / 'partA_index.csv'))}
lab = list(csv.DictReader(open(D / 'labels_partA_blind.csv')))
cidx = {r['clip']: r for r in csv.DictReader(open(D / 'partA_clip_index.csv'))}
p2 = list(csv.DictReader(open(D / 'pass2_partA_blind.csv')))
for row in ('REAL', 'BASE', 'T0_SYS'):
    L = [r for r in lab if idx[r['sheet']]['row'] == row]
    c = Counter(r['label'] for r in L)
    mv = Counter(r['note'] for r in L if r['label'] == 'MOVED')
    ga = Counter(r['note'] for r in L if r['label'] == 'GONE_ALTERED')
    st = Counter(r['note'] for r in L if r['label'] == 'STAYED' and r['note'])
    un = Counter(r['note'].split(';')[0] for r in L if r['label'] == 'UNSURE')
    P = [r for r in p2 if cidx[r['clip']]['row'] == row]
    print(row, 'sheets', len(L), dict(c))
    print('   MOVED notes', dict(mv), '| GONE notes', dict(ga), '| STAYED notes', dict(st))
    print('   UNSURE reasons', dict(un))
    print('   pass2 clips', len(P), 'knocked', dict(Counter(r['knocked'] for r in P)), 'lying total',
          sum(int(r['n_lying']) for r in P), 'frame', dict(Counter(r['frame'] for r in P)))
