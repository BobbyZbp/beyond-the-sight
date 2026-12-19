"""Card S3 (role scorer): add the new rows to the tables, append only. CPU only. Run after the reads (code/s3_read.py,
code/base2_read.py, code/t0_read.py, code/reread3.py). Uses the existing scorers unchanged (score_video.py, score_video3.py).
  1. manifest: new rows inserted as text before the closing "]" of "rows" (old text kept byte-identical as a prefix check).
  2. v1 / v2: score_video.py on the extended manifest into a scratch dir; every old line of video_rows_r{1,2}.csv must come
     out byte-identical (else stop, nothing written); then the NEW lines are appended to the two tables.
  3. v3: score_video3.py on the extended manifest -> tables/video_rows_r3.csv (new file, all rows).
  4. probes: own manifest tables/video_rows_probe_manifest.json (reference BASE_S0) -> tables/video_rows_probe_r{1,2}.csv + video_rows_r4.csv.
  5. tables/s3_paired_P_minus_BASE_v2.csv: P1-P3 minus BASE (H, F, d'; v2 and v3; same resamples), copied from the tables.
No verdict is written.
    PYTHONPATH= $B/env/rfr/bin/python code/s3_tables.py --scratch DIR
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
PY = '/pscratch/sd/b/bobby/rfr_b/env/rfr/bin/python'
T0 = [('T0_GT', 'GT', 1), ('T0_SYS', 'SYS_A0', 4), ('T0_SYSC_A0', 'SYSC_A0', 4), ('T0_NAIVE', 'NAIVE', 4),
      ('T0_SYSFIX', 'SYS', 4), ('T0_SYSFIX-C', 'SYS-C', 4), ('T0_NOGATEFIX', 'NOGATE', 4)]


def new_rows():
    rows = []
    for v, d in (('v1', 'T3'), ('v2', 'T3r2')):
        for p in ('P1', 'P2', 'P3'):
            rows.append(dict(name=p, readout=v, kind='video', K=1, files=['%s/base2_%s_p{k}.json' % (d, p)], points=[0, 2],
                             source='card S3: prompt-pushed VACE-1.3B, seed 0, jobs/run_base2/clips_B2_%s' % p))
        for n, f, K in T0:
            rows.append(dict(name=n, readout=v, kind='video', K=K, files=['%s/t0_%s_p{k}.json' % (d, f)], points=[0, 2],
                             source='card S3: Tier 0 scene-memory renders, folder sys/t0/%s (ROWS.md)' % f))
    return rows


def probe_manifest():
    M = {'_what': 'card S3: causal probes on base VACE-1.3B (decision C5, C11), 64 recordings, seed 0. Own manifest: a 64-recording row '
                  'would shrink the common pin set of tables/video_rows_r*.csv (reports_w/S2_report.md). Reference BASE_S0 = the '
                  'unedited seed-0 base VACE clips of the same recordings. v3 rows: T3r3/<name>_p{k}.json (score_video3.py --rows).',
         'reference': 'BASE_S0', 'points': [0, 8],
         'tables': {'v1': 'tables/video_rows_probe_r1.csv', 'v2': 'tables/video_rows_probe_r2.csv'}, 'rows': []}
    for v, d, real in (('v1', 'T3', 'T3/readout_real.json'), ('v2', 'T3r2', 'T3/readout2_real.json')):
        M['rows'].append(dict(name='REAL', readout=v, kind='real', K=1, files=[real]))
        M['rows'].append(dict(name='BASE_S0', readout=v, kind='video', K=1, files=['%s/base2_BASE_S0_p{k}.json' % d]))
        for r, pts in (('FREEZE', [0, 8]), ('REVERSE', [0, 8]), ('NOBALL', [8])):
            M['rows'].append(dict(name='PROBE_' + r, readout=v, kind='video', K=1, files=['%s/base2_%s_p{k}.json' % (d, r)], points=pts))
    return M


def sh(args, log):
    print('$', ' '.join(args)); r = subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=''))
    open(log, 'a').write('$ %s\n%s%s\n' % (' '.join(args), r.stdout, r.stderr))
    print(r.stdout[-3000:], r.stderr[-2000:]); assert r.returncode == 0, args


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--scratch', required=True); a = ap.parse_args()
    S = a.scratch; os.makedirs(S, exist_ok=True); log = OO + '/logs/s3_tables.log'
    man = OO + '/tables/video_rows_manifest.json'
    old_txt = open(OO + '/tables/_before_S3/video_rows_manifest.json').read()
    cur = open(man).read()
    assert cur == old_txt, 'manifest already changed since the S3 copy'
    # 1. manifest, text insertion
    tail = '\n  }\n ]\n}'
    assert old_txt.endswith(tail), repr(old_txt[-40:])
    ins = ''.join(',\n  ' + json.dumps(r) for r in new_rows())
    new_txt = old_txt[:-len(tail)] + '\n  }' + ins + '\n ]\n}'
    M = json.loads(new_txt)
    old = json.loads(old_txt)
    assert M['rows'][:len(old['rows'])] == old['rows'] and {k: v for k, v in M.items() if k != 'rows'} == {k: v for k, v in old.items() if k != 'rows'}
    # 2. v1 / v2 into scratch
    Ms = dict(M, tables={'v1': S + '/new_r1.csv', 'v2': S + '/new_r2.csv'}); json.dump(Ms, open(S + '/ext_manifest.json', 'w'), indent=1)
    for f in ('new_r1.csv', 'new_r2.csv'):
        if os.path.exists(S + '/' + f):
            os.remove(S + '/' + f)
    sh([PY, OO + '/code/score_video.py', '--manifest', S + '/ext_manifest.json'], log)
    append = {}
    for v, t in (('v1', 'video_rows_r1.csv'), ('v2', 'video_rows_r2.csv')):
        oldl = open(OO + '/tables/_before_S3/' + t).read().splitlines()
        newl = open(S + '/new_r%s.csv' % v[1]).read().splitlines()
        assert oldl[0] == newl[0]
        miss = [l for l in oldl if l not in newl]
        if miss:
            sys.exit('STOP: %d old lines of %s not reproduced with the new rows (common pin set changed?): %s' % (len(miss), t, miss[:3]))
        append[t] = [l for l in newl[1:] if l not in oldl]
        print(t, 'old lines reproduced', len(oldl) - 1, 'new lines', len(append[t]))
    # write: manifest, then append to the tables
    open(man, 'w').write(new_txt)
    for t, ls in append.items():
        cur = open(OO + '/tables/' + t).read()
        assert cur == open(OO + '/tables/_before_S3/' + t).read()
        with open(OO + '/tables/' + t, 'a') as f:
            f.write('\n'.join(ls) + '\n')
    # 3. v3, all manifest v2 video rows from T3r3
    sh([PY, OO + '/code/score_video3.py', '--manifest', man, '--out', OO + '/tables/video_rows_r3.csv'], log)
    # 4. probes
    pm = OO + '/tables/video_rows_probe_manifest.json'
    with open(pm, 'x') as f:
        json.dump(probe_manifest(), f, indent=1)
    sh([PY, OO + '/code/score_video.py', '--manifest', pm], log)
    # (v3 of the probes / P / Tier 0 rows not read: v3 dropped by the commander's addendum after v4 was adopted, C37)
    # 5. paired P - BASE (v2 here; v4 in code/s3_tables4.py)
    out = [['readout', 'row', 'point', 'subset', 'vs', 'n_pins', 'dH', 'dH_lo', 'dH_hi', 'dF', 'dF_lo', 'dF_hi', 'dd', 'dd_lo', 'dd_hi']]
    for t, pre in (('video_rows_r2.csv', 'd'),):
        for r in csv.DictReader(open(OO + '/tables/' + t)):
            if r['row'] in ('P1', 'P2', 'P3') and r['point'] in ('+0', '+2'):
                hk = 'dH' if 'dH' in r else 'dH3'; fk = 'dF' if 'dF' in r else 'dF3'
                out.append([r['readout'], r['row'], r['point'], r['subset'], r['vs'], r['n_pins']] +
                           [r[x] for x in (hk, hk + '_lo', hk + '_hi', fk, fk + '_lo', fk + '_hi', 'dd', 'dd_lo', 'dd_hi')])
    with open(OO + '/tables/s3_paired_P_minus_BASE_v2.csv', 'x', newline='') as f:
        csv.writer(f).writerows(out)
    # 6. one log line per new row
    import time
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    names = [('P1', 'prompt-pushed VACE-1.3B P1 (C5), seed 0, +0/+2'), ('P2', 'prompt-pushed VACE-1.3B P2 (C5), seed 0, +0/+2'),
             ('P3', 'prompt-pushed VACE-1.3B P3 (C5), seed 0, +0/+2')] + \
            [(n, 'Tier 0 scene-memory renders, folder sys/t0/%s, K=%d, +0/+2' % (f, K)) for n, f, K in T0] + \
            [('PROBE_FREEZE', 'causal probe FREEZE on base VACE (C5), 64 recordings, seed 0, +0/+8'),
             ('PROBE_REVERSE', 'causal probe REVERSE on base VACE (C5), 64 recordings, seed 0, +0/+8'),
             ('PROBE_NOBALL', 'causal probe NOBALL on base VACE (C5, C11), 64 recordings, seed 0, +8 only'),
             ('BASE_S0', 'probe reference: base VACE seed 0 on the 64 probe recordings, +0/+8')]
    with open(OO + '/logs/method_variants.jsonl', 'a') as f:
        for n, what in names:
            f.write(json.dumps(dict(time=now, method='S3_SCORE_ROW', variant=n, what=what, readouts=['v1', 'v2', 'v4'],
                                    status='scored, EXPLORATORY, no verdict (card S3)',
                                    tables=('tables/video_rows_probe_r{1,2}.csv + video_rows_r4.csv' if n.startswith(('PROBE', 'BASE_S0')) else 'tables/video_rows_r{1,2,4}.csv'),
                                    source='code/s3_read.py, code/base2_read.py, code/t0_read.py, code/s3_tables.py')) + '\n')
    print('done')


if __name__ == '__main__':
    main()
