"""Does the energy score see dependence between pins at our sizes? (papers/LOG_B.md idea 3; Marcotte et al. 2304.09836 report that
multivariate proper scores mostly detect marginal errors.) Descriptive analysis, no rule.
For each row (A0, STEPB2M, EGB-T_s0, EGB-L_s0) and point (+0, +2, +8), per recording, from the same weighted forecast:
  CONTROL: M = 1000 members resampled by weight, one index per member for ALL pins (dependence kept);
  SHUFFLED: M = 1000 members, an independent index per PIN (each pin's marginal kept, dependence between pins destroyed).
ES of each (uniform weights). If SHUFFLED - CONTROL is about 0, the energy score cannot see the dependence here, and a row's
joint loss is a loss in its per-pin pose marginals. Seeds: default_rng([crc32(item), 1]).
Paired over recordings, harness.boot (10,000, default_rng(0)).
  python es_dependence.py [--quick]  -> tables/es_dependence.csv
"""
import json, sys, zlib
import numpy as np
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
sys.path.insert(1, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
from v3 import harness as H  # noqa: E402
import score as S  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
ROWS = ('A0', 'STEPB2M', 'EGB-T_s0', 'EGB-L_s0')


def es_uniform(X, y):
    t1 = float(np.mean(np.linalg.norm(X - y, axis=1)))
    G = X @ X.T; n2 = np.diag(G)
    D = np.sqrt(np.maximum(n2[:, None] + n2[None, :] - 2 * G, 0))
    return t1 - 0.5 * float(D.mean())


def main(quick=False):
    out = ['point,row,n_rec,es_control,es_shuffled,diff_shuffled_minus_control,ci_lo,ci_hi,source']
    pair = {}
    for point in (0, 2, 8):
        its = S.runs_items(point)
        extra = S.extra_sample_rows(point)
        for name in ROWS:
            if name not in ('A0', 'STEPB2M') and name not in extra:
                continue
            c, sh = {}, {}
            for s in (sorted(its)[:3] if quick else sorted(its)):
                it = its[s]; truth = dict(np.load(it['sealed']))
                f = it[name] if name in ('A0', 'STEPB2M') else extra[name] + '/' + it['item'] + '.npz'
                fc = np.load(f)
                ks = [k for k in range(len(truth['role'])) if truth['role'][k] == 2 and truth['turn_valid'][k] and truth['return_valid'][k]]
                P, w = np.asarray(fc['position'], float)[:, ks], np.asarray(fc['weight'], float)
                w = w / w.sum(); y = truth['return_position'][ks].reshape(-1)
                rng = np.random.default_rng([zlib.crc32(it['item'].encode()), 1])
                M = 1000
                i = rng.choice(len(w), size=M, p=w)
                c[s] = es_uniform(P[i].reshape(M, -1), y)
                J = rng.choice(len(w), size=(M, len(ks)), p=w)
                sh[s] = es_uniform(P[J, np.arange(len(ks))[None, :]].reshape(M, -1), y)
            S_ = sorted(c)
            d = np.array([sh[s] - c[s] for s in S_]); bs = H.boot(d)
            out.append('%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%s' % (point, name, len(S_), np.mean(list(c.values())), np.mean(list(sh.values())),
                                                               d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5),
                                                               'forecast npz (score.runs_items / extra_sample_rows)'))
            pair[(point, name)] = (c, sh)
            print(out[-1], flush=True)
    # EGB-L - STEPB2M and EGB-T - A0 under CONTROL and under SHUFFLED: does the joint loss survive without dependence?
    out.append('')
    out.append('point,comparison,ensemble,n_rec,mean_diff,ci_lo,ci_hi')
    for point in (0, 2, 8):
        for a, b in (('EGB-L_s0', 'STEPB2M'), ('EGB-T_s0', 'A0')):
            if (point, a) not in pair or (point, b) not in pair:
                continue
            for k, lab in ((0, 'control'), (1, 'shuffled')):
                A, B = pair[(point, a)][k], pair[(point, b)][k]
                S_ = sorted(set(A) & set(B)); d = np.array([A[s] - B[s] for s in S_]); bs = H.boot(d)
                out.append('%d,%s - %s,%s,%d,%.4f,%.4f,%.4f' % (point, a, b, lab, len(S_), d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
                print(out[-1], flush=True)
    if not quick:
        open(OO + '/tables/es_dependence.csv', 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main('--quick' in sys.argv)
