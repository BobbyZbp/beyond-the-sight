"""T3 nearest-neighbour copy baseline and T3b memorisation signature (overfit/STEP1_DESIGN.md, written before this ran). CPU only.
For each dev recording r (126) at each point, neighbours come from the dev recordings of the OTHER layout folds (all of them are
training recordings of r's LoRA adapter; the 51 unscored TRAIN recordings have no scored outcomes and are not in the pool).
Input-only distance: D = z(layout) + z(ball), with
  layout = mean Hungarian-matched x-y distance of the scored pins at the first seen frame;
  ball   = Euclidean distance of the ball's [position, velocity] at its last valid seen frame, each of the 6 features standardised over
           the 126 recordings; z() standardises each distance over all ordered pairs of the 126 (no outcomes used).
Copy (k = 1): each pin of r takes the outcome (moved, at the same point) of its matched pin in the nearest neighbour; pins left
unmatched take that neighbour's moved rate. k = 5: mean of the five neighbours' copies. Score: per-recording all-pin moved Brier.
Rows: LORA-OOV (cross-fitted), base VACE-1.3B (seeds 0-2), read-out on real frames, FROZEN, A0, T-PLATT, on the LoRA pin set (A6:
pins read in all 3 seeds by LoRA and base and readable on real frames); pose rows also on all scored pins.
Rule: a row "clearly beats the copy" if row - copy has its 95 % CI (paired bootstrap over recordings, harness.boot) entirely below 0.
T3b: on pins where the k = 1 copy is wrong, share of LoRA seed calls equal to the copy minus the same share for base (per pin
1 - |p - copy|), pooled over pins; bootstrap over recordings (default_rng(0), 10,000). MEMORISING if > +0.10 with CI above 0.
    PYTHONPATH=.../rfr-v2-stage0 python ovf_t3.py  ->  overfit/results/T3.json, tables/ovf_t3.csv
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E  # noqa: E402
from v3 import harness as H  # noqa: E402

OO = E.OO
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
POINTS = (0, 2, 8)
NS = 3


def read_p(path):
    d = json.load(open(path))
    return {(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1])): v for k, v in d['p'].items() if d['K_per_pin'][k] == NS}


def inputs(seen_path, pins):
    g = np.load(seen_path)
    ids = list(g['object_ids'])
    lay = []
    for o in pins:
        c = ids.index(o); ok = np.where(g['valid'][:, c])[0]
        lay.append(g['position'][ok[0], c, :2])
    b = [i for i, r in enumerate(g['role']) if r == 1]
    assert len(b) == 1, seen_path
    ok = np.where(g['valid'][:, b[0]])[0]
    p1 = g['position'][ok[-1], b[0]]
    if len(ok) >= 2:
        v = (p1 - g['position'][ok[-2], b[0]]) / float(g['frames'][ok[-1]] - g['frames'][ok[-2]])
    else:
        v = np.zeros(3)
    return np.array(lay), np.r_[p1, v]


def hung(A, Bp):
    D = np.linalg.norm(A[:, None] - Bp[None], axis=2)
    r, c = linear_sum_assignment(D)
    return D[r, c].mean(), dict(zip(r.tolist(), c.tolist()))


def pooled_boot(num_a, num_b, den, B=10000, seed=0):
    num_a, num_b, den = map(np.asarray, (num_a, num_b, den))
    idx = np.random.default_rng(seed).integers(0, len(den), size=(B, len(den)))
    st = (num_a[idx].sum(1) - num_b[idx].sum(1)) / den[idx].sum(1)
    return float((num_a.sum() - num_b.sum()) / den.sum()), float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def main():
    fold = {s: int(v) for s, v in json.load(open(FOLDS))['fold'].items()}
    R = json.load(open(OO + '/T3/readout_real.json'))['pins']
    real = {(s, int(o)): float(v['moved']) for s, d in R.items() for o, v in d.items()}
    pins_dump = {}
    out, rows_csv = dict(rule='overfit/STEP1_DESIGN.md T3/T3b', points={}), ['point,pinset,row,n_rec,mean_row,mean_copy,diff,lo,hi,clearly_beats_copy,k']
    for k in POINTS:
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        truth = {(o['scene'], int(o['object'])): float(o['outcome']) for o in P if o['method'] == 'FROZEN'}
        pose = {m: {(o['scene'], int(o['object'])): o['p'] for o in P if o['method'] == m} for m in ('FROZEN', 'A0', 'T-PLATT')}
        dev = sorted({s for s, _ in truth})
        pins = {s: sorted(o for t, o in truth if t == s) for s in dev}
        its = E.items_for(k)
        X = {s: inputs(its[s]['seen'], pins[s]) for s in dev}
        ball = np.array([X[s][1] for s in dev]); bz = (ball - ball.mean(0)) / ball.std(0)
        n = len(dev); DL = np.zeros((n, n)); DB = np.zeros((n, n)); M = {}
        for i, s in enumerate(dev):
            for j, t in enumerate(dev):
                if i != j:
                    DL[i, j], M[(s, t)] = hung(X[s][0], X[t][0])
                    DB[i, j] = np.linalg.norm(bz[i] - bz[j])
        off = ~np.eye(n, dtype=bool)
        D = (DL - DL[off].mean()) / DL[off].std() + (DB - DB[off].mean()) / DB[off].std()
        copy = {1: {}, 5: {}}; nb_used = {}
        for i, s in enumerate(dev):
            pool = [j for j in range(n) if fold[dev[j]] != fold[s]]
            assert pool and all(fold[dev[j]] != fold[s] for j in pool)          # guard: never a neighbour from r's own fold
            order = sorted(pool, key=lambda j: D[i, j])
            nb_used[s] = [dev[j] for j in order[:5]]
            per = []
            for t in nb_used[s]:
                m = M[(s, t)]; rate = np.mean([truth[(t, o)] for o in pins[t]])
                per.append([truth[(t, pins[t][m[a]])] if a in m else rate for a in range(len(pins[s]))])
            per = np.array(per)
            for a, o in enumerate(pins[s]):
                copy[1][(s, o)] = float(per[0, a]); copy[5][(s, o)] = float(per.mean(0)[a])
        lora = {}
        for K in range(5):
            for q, v in read_p(OO + '/T3/lora_full_f%d_p%d.json' % (K, k)).items():
                assert fold[q[0]] == K
                lora[q] = v
        base = read_p(OO + '/T3/video_s012_p%d.json' % k)
        keys = sorted(set(lora) & set(base) & set(real) & set(truth))
        allk = sorted(truth)
        src = dict(LORA_OOV=lora, BASE_VACE=base, READOUT_REAL=real, FROZEN=pose['FROZEN'], A0=pose['A0'], T_PLATT=pose['T-PLATT'])

        def per_rec(pred, ks):
            d = {}
            for q in ks:
                d.setdefault(q[0], []).append((pred[q] - truth[q]) ** 2)
            return {s: float(np.mean(v)) for s, v in d.items()}
        res = {}
        for pinset, ks, rws in (('lora_pins', keys, list(src)), ('all_pins', allk, ['FROZEN', 'A0', 'T_PLATT'])):
            for kk in (1, 5):
                C = per_rec(copy[kk], ks)
                res['%s|copy_k%d' % (pinset, kk)] = dict(mean=float(np.mean(list(C.values()))), n_rec=len(C), n_pins=len(ks))
                for r in rws:
                    A = per_rec(src[r], ks); S = sorted(set(A) & set(C))
                    d = np.array([A[s] - C[s] for s in S]); bs = H.boot(d)
                    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
                    res['%s|%s|k%d' % (pinset, r, kk)] = dict(row=float(np.mean([A[s] for s in S])), copy=float(np.mean([C[s] for s in S])),
                                                             diff=float(d.mean()), lo=lo, hi=hi, beats=hi < 0, n=len(S))
                    rows_csv.append('%d,%s,%s,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,%s,%d' % (k, pinset, r, len(S), np.mean([A[s] for s in S]),
                                                                                   np.mean([C[s] for s in S]), d.mean(), lo, hi, hi < 0, kk))
        # T3b
        wrong = [q for q in keys if copy[1][q] != truth[q]]
        recs = sorted({q[0] for q in wrong})
        na = [sum(1 - abs(lora[q] - copy[1][q]) for q in wrong if q[0] == s) for s in recs]
        nb = [sum(1 - abs(base[q] - copy[1][q]) for q in wrong if q[0] == s) for s in recs]
        dn = [sum(1 for q in wrong if q[0] == s) for s in recs]
        m, lo, hi = pooled_boot(na, nb, dn)
        res['T3b'] = dict(pins_copy_wrong=len(wrong), recordings=len(recs), lora_agree=float(sum(na) / sum(dn)), base_agree=float(sum(nb) / sum(dn)),
                          diff=m, lo=lo, hi=hi, memorising=m > 0.10 and lo > 0)
        frac = [q for q in wrong if copy[1][q] not in (0.0, 1.0)]          # unmatched pins (neighbour has fewer pins): fractional copy
        w2 = [q for q in wrong if q not in set(frac)]; r2 = sorted({q[0] for q in w2})
        m2, l2, h2 = pooled_boot([sum(1 - abs(lora[q] - copy[1][q]) for q in w2 if q[0] == s) for s in r2],
                                 [sum(1 - abs(base[q] - copy[1][q]) for q in w2 if q[0] == s) for s in r2],
                                 [sum(1 for q in w2 if q[0] == s) for s in r2])
        res['T3b']['unmatched_pins_in_copy_wrong'] = len(frac)
        res['T3b_matched_only_post_hoc'] = dict(label='post hoc (added after the first T3 output, on review)', pins=len(w2), diff=m2, lo=l2, hi=h2)
        res['copy_accuracy_k1_lora_pins'] = float(np.mean([copy[1][q] == truth[q] for q in keys]))
        res['nearest_examples'] = {s: nb_used[s][0] for s in dev[:5]}
        out['points']['+%d' % k] = res
        pins_dump['+%d' % k] = dict(nearest={s: nb_used[s][0] for s in dev}, pins=[dict(scene=q[0], object=q[1], truth=truth[q], copy1=copy[1][q], copy5=copy[5][q],
                                     lora=lora.get(q), base=base.get(q), in_lora_set=q in set(keys)) for q in allk])
        print('+%d pins %d recs %d | copy k1 %.4f k5 %.4f | LoRA %.4f base %.4f FROZEN %.4f A0 %.4f | T3b %+.3f [%+.3f, %+.3f]' % (
            k, len(keys), len({q[0] for q in keys}), res['lora_pins|copy_k1']['mean'], res['lora_pins|copy_k5']['mean'],
            res['lora_pins|LORA_OOV|k1']['row'], res['lora_pins|BASE_VACE|k1']['row'], res['lora_pins|FROZEN|k1']['row'],
            res['lora_pins|A0|k1']['row'], m, lo, hi), flush=True)
    os.makedirs(OO + '/overfit/results', exist_ok=True)
    json.dump(out, open(OO + '/overfit/results/T3.json', 'w'), indent=1)
    json.dump(pins_dump, open(OO + '/overfit/results/T3_pins.json', 'w'))
    open(OO + '/tables/ovf_t3.csv', 'w').write('\n'.join(rows_csv) + '\n')


if __name__ == '__main__':
    main()
