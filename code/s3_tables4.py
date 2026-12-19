"""Card S3 addendum (role scorer): tables/video_rows_r4.csv under read-out v4 (decision C37), scored by code/score_video4.py's
`score` (C26a (i): H3, F3, gone/altered shares, d-prime with +0.5 correction, recording bootstrap 10,000 with default_rng(0),
REAL row first, fa_limit = REAL F3 + .03, paired differences against the reference on the same recordings and objects).
Groups (a row that covers fewer objects would shrink the common set of every row, so it is scored in its own group):
  ALL126  : every row of T3r4 whose objects at a point include all of BASE's objects there (126 recordings); reference BASE.
  SUB_<row>: a row on a recording subset, scored with BASE on the same recordings and objects; reference BASE.
  PROBES  : PROBE_FREEZE / PROBE_REVERSE / PROBE_NOBALL with BASE_S0 (unedited seed-0 base VACE, same 64 recordings); reference BASE_S0.
Columns: group, seeds, then score_video4.py's columns. Also tables/s3_paired_P_minus_BASE_v4.csv. New files only; no verdict.
    PYTHONPATH= $B/env/rfr/bin/python code/s3_tables4.py
"""
import csv
import io
import json
import os
import sys

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
sys.path.insert(0, OO + '/code')
import score_video4 as S4  # noqa: E402

K = {'BASE': 3, 'LORA_D': 3, 'FROZEN_VIDEO': 1, 'P1': 1, 'P2': 1, 'P3': 1, 'P1_S1': 1, 'P2_S1': 1, 'P3_S1': 1, 'VACE14B': 2,
     'WANI2V14B': 2, 'COGVX5BI2V': 2, 'T0_GT': 1, 'T0_SYS': 4, 'T0_NAIVE': 4, 'T0_SYSC_A0': 4, 'T0_SYSFIX': 4, 'T0_SYSFIX-C': 4,
     'T0_NOGATEFIX': 4, 'BASE_S0': 1, 'PROBE_FREEZE': 1, 'PROBE_REVERSE': 1, 'PROBE_NOBALL': 1}
ORDER = list(K)
PROBES = ('BASE_S0', 'PROBE_FREEZE', 'PROBE_REVERSE', 'PROBE_NOBALL')


def f(n, k):
    return OO + '/T3r4/%s_p%d.json' % (n, k)


def objs(n, k):
    d = json.load(open(f(n, k)))
    return {x for x, v in d['K_per_pin'].items() if v >= K[n]}, d.get('seeds'), d.get('recordings')


def main():
    out_t = OO + '/tables/video_rows_r4.csv'; out_p = OO + '/tables/s3_paired_P_minus_BASE_v4.csv'
    for x in (out_t, out_p):
        if os.path.exists(x):
            sys.exit('refusing to overwrite ' + x)
    groups = {}   # (group, point) -> rows
    seeds = {}
    for k in (0, 2, 8):
        if not os.path.exists(f('BASE', k)):
            continue
        base, _, _ = objs('BASE', k)
        for n in ORDER:
            if n in PROBES or not os.path.exists(f(n, k)):
                continue
            o, sd, nrec = objs(n, k); seeds[(n, k)] = '+'.join(sd or [])
            g = 'ALL126' if base <= o else 'SUB_' + n
            groups.setdefault((g, k), []).append(n)
            print('+%d %-13s recordings %s objects %d (BASE %d) -> %s' % (k, n, nrec, len(o), len(base), g))
        for n in PROBES:
            if os.path.exists(f(n, k)):
                o, sd, nrec = objs(n, k); seeds[(n, k)] = '+'.join(sd or [])
                groups.setdefault(('PROBES', k), []).append(n)
                print('+%d %-13s recordings %s objects %d -> PROBES' % (k, n, nrec, len(o)))
    head = None; lines = []
    gorder = sorted(groups, key=lambda x: ({'ALL126': 0, 'PROBES': 2}.get(x[0], 1), x[0], x[1]))
    for g, k in gorder:
        names = groups[(g, k)]
        if g.startswith('SUB_'):
            names = ['BASE'] + names
        ref = 'BASE_S0' if g == 'PROBES' else 'BASE'
        rows = [(n, 'T3r4/%s_p{k}.json' % n, K[n]) for n in names]
        L = S4.score(rows, ref, [k])
        head = L[0]
        for l in L[1:]:
            c = l.split(',')
            lines.append(','.join([g, seeds.get((c[1], k), 'real' if c[1] == 'REAL' else '')] + c))
    with open(out_t, 'x') as fh:
        fh.write('group,seeds,' + head + '\n' + '\n'.join(lines) + '\n')
    rd = list(csv.DictReader(open(out_t)))
    with open(out_p, 'x', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['readout', 'group', 'row', 'point', 'subset', 'vs', 'n_rec', 'n_pins', 'dH3', 'dH3_lo', 'dH3_hi', 'dF3', 'dF3_lo', 'dF3_hi', 'dd', 'dd_lo', 'dd_hi'])
        for r in rd:
            if r['row'] in ('P1', 'P2', 'P3', 'P1_S1', 'P2_S1', 'P3_S1') and r['vs']:
                w.writerow([r['readout'], r['group'], r['row'], r['point'], r['subset'], r['vs'], r['n_rec'], r['n_pins']] +
                           [r[x] for x in ('dH3', 'dH3_lo', 'dH3_hi', 'dF3', 'dF3_lo', 'dF3_hi', 'dd', 'dd_lo', 'dd_hi')])
    print('wrote', out_t, len(lines), 'lines;', out_p)


if __name__ == '__main__':
    main()
