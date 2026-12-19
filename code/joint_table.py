"""Joint-score table (D4): per point and row, mean energy score (pin end centroids, metres; per recording, then mean) and the
outside-rate (16 draws; ideal 2/17 = 0.118), plus paired differences against A0, STEPB2M and FROZEN (bootstrap over
recordings, 10,000, default_rng(0) via the harness).
  python joint_table.py  -> tables/joint_scores.csv, tables/joint_paired.csv   (reads T2/scores/joint_p<k>.json)
"""
import json, os, sys
import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'


def main():
    a = ['point,row,n_rec,energy_score,ci_lo,ci_hi,outside_rate,ideal,source']
    b = ['point,row,minus,mean_diff,ci_lo,ci_hi,n_rec,source']
    for p in (0, 2, 8):
        fn = OO + '/T2/scores/joint_p%d.json' % p
        if not os.path.exists(fn):
            continue
        R = json.load(open(fn))['rows']
        src = 'oov2/T2/scores/joint_p%d.json' % p
        for r in sorted(R):
            v = np.array([R[r][s]['es'] for s in sorted(R[r])])
            bs = H.boot(v)
            a.append('%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%s' % (p, r, len(v), v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5),
                                                          np.mean([R[r][s]['outside'] for s in R[r]]), 2 / 17, src))
            for ref in ('A0', 'STEPB2M', 'FROZEN'):
                if ref == r or ref not in R:
                    continue
                S = sorted(set(R[r]) & set(R[ref]))
                d = np.array([R[r][s]['es'] - R[ref][s]['es'] for s in S])
                bs = H.boot(d)
                b.append('%d,%s,%s,%.4f,%.4f,%.4f,%d,%s' % (p, r, ref, d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(S), src))
    open(OO + '/tables/joint_scores.csv', 'w').write('\n'.join(a) + '\n')
    open(OO + '/tables/joint_paired.csv', 'w').write('\n'.join(b) + '\n')
    print('\n'.join(a))


if __name__ == '__main__':
    main()
