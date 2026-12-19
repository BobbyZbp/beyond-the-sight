"""Main table (D1 Table 1, D4): every row in the AUTONOMY ORDER baseline list plus the method rows, at +0, +2, +8, all pins:
per-recording mean Brier for moved and fell (95 % CI), energy score (metres) and outside-rate where the row has samples.
The strongest baseline per metric and point (best of T-PLATT, CLIMRANK, FROZEN, by mean) is marked.
Sources: tables/rows_by_point.csv (score.py decide), tables/joint_scores.csv (joint_table.py), tables/rank_14b_p0.csv (VACE-14B, +0).
  python main_table.py -> tables/main_table.csv, report/main_table.md
"""
import csv
OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
ROWS = [('FROZEN', 'FROZEN (persistence)'), ('CLIM', 'CLIM'), ('CLIMRANK', 'CLIMRANK'), ('A0', 'A0 physics teacher'),
        ('T-PLATT', 'A0 + Platt (cross-fitted)'), ('STEPB2M', 'STEPB2M learned rollout'), ('L-PLATT', 'STEPB2M + Platt'),
        ('VIDEO', 'VACE-1.3B video (seeds 0-3)'), ('VIDEO-14B', 'VACE-14B video (seeds 0-1; +0 only)'), ('VIDEO-S012', 'VACE-1.3B video (seeds 0-2; method d comparison)'),
        ('LORA-OOV', 'LORA-OOV (method d; seeds 0-2; cross-fitted)'), ('EGB-T_s0', 'EGB-T'), ('EGB-L_s0', 'EGB-L'), ('CMR-T_s0', 'CMR-T (M1)'),
        ('CMR-L_s0', 'CMR-L (M1)'), ('TSEL_s0', 'TSEL (M2)'), ('STACK_s0', 'STACK (M4)'), ('EGB-F_s0', 'EGB-F (M5)'), ('ORACLE', 'ORACLE (background)')]
B = {(r['point'], r['row']): r for r in csv.DictReader(open(OO + '/tables/rows_by_point.csv')) if r['subset'] == 'all'}
# VACE-14B at +0 (report/w14b_full_p0_rule.md): same 1,007 pins and bootstrap as the VIDEO row (its +0 value is reproduced
# there exactly: 0.3979 [0.3675, 0.4291]); source tables/rank_14b_p0.csv (code/rank_14b.py).
for r in csv.DictReader(open(OO + '/tables/rank_14b_p0.csv')):
    if r['score'] == 'brier_all_object' and r['row'] == 'VIDEO-14B_s0-1':
        B[('0', 'VIDEO-14B')] = dict(brier_moved=r['mean'], ci_lo=r['ci_lo'], ci_hi=r['ci_hi'], brier_fell='', ci_lo_f='', ci_hi_f='')
    if r['score'] == 'brier_all_object' and r['row'] == 'VIDEO-1.3B_s0-3':
        assert abs(float(r['mean']) - float(B[('0', 'VIDEO')]['brier_moved'])) < 1e-4, 'pin set differs from the VIDEO row'
# Method d (decision_B.md): plain VACE-1.3B seeds 0-2 and LORA-OOV seeds 0-2 on the same 1,007 pins, from tables/lora_full.csv
# (code/lora_full.py, rows sec_brier_vs_base: mean_b = plain, mean_a = LoRA). Per-row CIs are not in that file; the CI of
# LoRA - plain is (report Section 5), so the CI columns stay empty for these two rows.
for r in csv.DictReader(open(OO + '/tables/lora_full.csv')):
    if r['test'] == 'sec_brier_vs_base':
        B[(r['point'], 'VIDEO-S012')] = dict(brier_moved=r['mean_b'], ci_lo='', ci_hi='', brier_fell='', ci_lo_f='', ci_hi_f='')
        B[(r['point'], 'LORA-OOV')] = dict(brier_moved=r['mean_a'], ci_lo='', ci_hi='', brier_fell='', ci_lo_f='', ci_hi_f='')
try:
    J = {(r['point'], r['row']): r for r in csv.DictReader(open(OO + '/tables/joint_scores.csv'))}
except FileNotFoundError:
    J = {}
best = {}
for p in ('0', '2', '8'):
    for col in ('brier_moved', 'brier_fell'):
        c = {m: float(B[(p, m)][col]) for m in ('T-PLATT', 'CLIMRANK', 'FROZEN') if (p, m) in B and B[(p, m)][col] not in ('', 'nan')}
        best[(p, col)] = min(c, key=c.get) if c else None
out = ['row,label,point,brier_moved,ci_lo,ci_hi,brier_fell,ci_lo_f,ci_hi_f,energy_score,outside_rate,strongest_moved,strongest_fell,source']
md = ['| row | +0 moved | +0 fell | +0 ES | +2 moved | +2 fell | +2 ES | +8 moved | +8 fell | +8 ES |', '|---|' + '---|' * 9]
for m, lab in ROWS:
    cells, have = [], False
    for p in ('0', '2', '8'):
        r = B.get((p, m)); j = J.get((p, m))
        if r:
            have = True
            bm, bf = r['brier_moved'], r['brier_fell']
            bf_ok = bf not in ('', 'nan')
            srcf = {'VIDEO-14B': 'tables/rank_14b_p0.csv', 'VIDEO-S012': 'tables/lora_full.csv', 'LORA-OOV': 'tables/lora_full.csv'}.get(m, 'tables/rows_by_point.csv')
            out.append('%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s%s' % (
                m, lab, p, bm, r['ci_lo'], r['ci_hi'], bf if bf_ok else '', r['ci_lo_f'] if bf_ok else '', r['ci_hi_f'] if bf_ok else '',
                j['energy_score'] if j else '', j['outside_rate'] if j else '', int(best[(p, 'brier_moved')] == m), int(best[(p, 'brier_fell')] == m),
                srcf, ' + tables/joint_scores.csv' if j else ''))
            s1 = '%.3f' % float(bm) + ('*' if best[(p, 'brier_moved')] == m else '')
            s2 = ('%.3f' % float(bf) + ('*' if best[(p, 'brier_fell')] == m else '')) if bf_ok else 'n/a'
            s3 = '%.3f' % float(j['energy_score']) if j else 'n/a'
            cells += [s1, s2, s3]
        else:
            cells += ['', '', '']
    if have:
        md.append('| %s | %s |' % (lab, ' | '.join(cells)))
open(OO + '/tables/main_table.csv', 'w').write('\n'.join(out) + '\n')
open(OO + '/report/main_table.md', 'w').write(
    'Per-recording mean Brier (lower is better), all 1,008 pins of 126 TRAIN recordings; ES = energy score of pin end centroids (m).\n'
    '* = strongest baseline (best of A0 + Platt, CLIMRANK, FROZEN) for that metric and point. Method rows: seed 0 (seeds 1-2 agree\n'
    'to the third decimal). VIDEO scores moved only. ORACLE sees the outcome (background, PAUSED by G0d). EXPLORATORY (dev set).\n'
    'Sources: tables/main_table.csv (from tables/rows_by_point.csv, tables/joint_scores.csv and, for VACE-14B, tables/rank_14b_p0.csv;\n'
    'for the two method d rows, tables/lora_full.csv: 1,007 readable pins, CI of LoRA - plain in Section 5).\n\n' + '\n'.join(md) + '\n')
print('\n'.join(md))
