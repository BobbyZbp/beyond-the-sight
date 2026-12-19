"""G1 scorer (task card cards/G1_scorer.md; rules decision.md C1, unchanged). CPU only, reads TRAIN dev results only.
Per row x point (+0/+2/+8) x subset (all objects = 1,007-pin set; undecided = FROZEN split == 'undecided', i.e. not seen moving):
  called moved if p >= 0.5; H = hits / n_moved, F = false alarms / n_stayed, pooled over objects.
  d-prime = Phi^-1(H') - Phi^-1(F'), H' = (hits+.5)/(n_moved+1), F' = (fa+.5)/(n_stayed+1).
  CI: bootstrap over recordings (10,000, numpy default_rng(0), one fresh generator per row x point x subset), pooled ratios
  recomputed in each resample; percentile 2.5/97.5. Resamples with n_moved = 0 (or n_stayed = 0) give no raw H (F) and are
  dropped for that ratio's CI only (count logged); d-prime is defined in every resample by the correction.
  Brier = pooled mean (p - o)^2; Murphy decomposition with p rounded to 11 bins (0, .1, ..., 1):
  resolution = sum_k n_k (obar_k - obar)^2 / N, reliability = sum_k n_k (f_k - obar_k)^2 / N (f_k = bin value),
  uncertainty = obar (1 - obar).
Truth = FROZEN rows' outcome. Pin set = pins in LoRA (K_per_pin == 3, cross-fitted folds), base (video_s012, K == 3), real-frame
read-out and truth (as ovf_t3.py / lora_full.py). Check: mean over recordings of per-recording moved Brier, LoRA and base.
    PYTHONPATH=$B/deps/code/rfr-v2-stage0 $B/env/rfr/bin/python g1_resolution.py -> tables/g1_resolution.csv (+ stdout)
"""
import json
import sys

import numpy as np
from scipy.stats import norm

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
POINTS = (0, 2, 8)
NS = 3
B = 10000
POSE = ('A0', 'A0FIX', 'STEPB2M', 'EGB-T_s0', 'T-PLATT', 'FROZEN', 'CLIM', 'CLIMRANK')
CHECK = {'LORA_OOV': (0.3875, 0.3244, 0.1929), 'BASE_VACE': (0.3995, 0.3381, 0.2070)}


def read_p(path):
    d = json.load(open(path))
    return {(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1])): float(v) for k, v in d['p'].items() if d['K_per_pin'][k] == NS}


def stats(recs, per):
    """per: dict rec -> (hits, n_moved, fa, n_stayed). Returns point estimates and bootstrap CIs."""
    X = np.array([per[s] for s in recs], float)
    h, nm, fa, ns = X.sum(0)
    dp = lambda h, nm, fa, ns: norm.ppf((h + .5) / (nm + 1)) - norm.ppf((fa + .5) / (ns + 1))
    idx = np.random.default_rng(0).integers(0, len(X), size=(B, len(X)))
    S = X[idx].sum(1)                                     # (B, 4)
    with np.errstate(invalid='ignore', divide='ignore'):
        Hb = np.where(S[:, 1] > 0, S[:, 0] / S[:, 1], np.nan)
        Fb = np.where(S[:, 3] > 0, S[:, 2] / S[:, 3], np.nan)
    Db = dp(S[:, 0], S[:, 1], S[:, 2], S[:, 3])
    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if np.isfinite(v).any() else (np.nan, np.nan)
    return dict(n_moved=int(nm), n_stayed=int(ns), H=h / nm if nm else np.nan, F=fa / ns if ns else np.nan,
                dprime=float(dp(h, nm, fa, ns)), Hci=ci(Hb), Fci=ci(Fb), dci=ci(Db),
                dropH=int(np.isnan(Hb).sum()), dropF=int(np.isnan(Fb).sum()))


def murphy(p, o):
    p, o = np.asarray(p, float), np.asarray(o, float)
    N = len(p); ob = o.mean(); f = np.round(p * 10) / 10
    res = rel = 0.0
    for b in np.unique(f):
        m = f == b; nk = m.sum(); obk = o[m].mean()
        res += nk * (obk - ob) ** 2; rel += nk * (b - obk) ** 2
    return float(np.mean((p - o) ** 2)), res / N, rel / N, ob * (1 - ob)


def main():
    fold = {s: int(v) for s, v in json.load(open(FOLDS))['fold'].items()}
    R = json.load(open(OO + '/T3/readout_real.json'))['pins']
    real = {(s, int(o)): float(v['moved']) for s, d in R.items() for o, v in d.items()}
    lines = ['row,point,subset,n_rec,n_moved,n_stayed,H,H_lo,H_hi,F,F_lo,F_hi,dprime,d_lo,d_hi,brier,resolution,reliability,uncertainty']
    ok_all = True
    for ki, k in enumerate(POINTS):
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
        truth = {q: float(o['outcome']) for q, o in fr.items()}
        split = {q: o['split'] for q, o in fr.items()}
        lora = {}
        for K in range(5):
            for q, v in read_p(OO + '/T3/lora_full_f%d_p%d.json' % (K, k)).items():
                assert fold[q[0]] == K and q not in lora
                lora[q] = v
        base = read_p(OO + '/T3/video_s012_p%d.json' % k)
        keys = sorted(set(lora) & set(base) & set(real) & set(truth))
        src = {'BASE_VACE': base, 'LORA_OOV': lora}
        for m in POSE:
            src[m] = {(o['scene'], int(o['object'])): float(o['p']) for o in P if o['method'] == m}
        src['READOUT_REAL'] = real
        # check values
        for row, vals in CHECK.items():
            d = {}
            for q in keys:
                d.setdefault(q[0], []).append((src[row][q] - truth[q]) ** 2)
            v = float(np.mean([np.mean(x) for x in d.values()]))
            good = round(v, 4) == vals[ki]
            ok_all &= good
            print('CHECK +%d %s per-recording moved Brier %.4f (target %.4f) %s' % (k, row, v, vals[ki], 'OK' if good else 'MISMATCH'))
        print('+%d pins %d recordings %d (truth pins %d)' % (k, len(keys), len({q[0] for q in keys}), len(truth)))
        for row, pred in src.items():
            miss = [q for q in keys if q not in pred]
            if miss:
                print('SKIP %s +%d: %d pins missing' % (row, k, len(miss)))
                continue
            for sub, sel in (('all', lambda q: True), ('undecided', lambda q: split[q] == 'undecided')):
                ks = [q for q in keys if sel(q)]
                per = {}
                for q in ks:
                    c = pred[q] >= 0.5; t = truth[q] == 1
                    a = per.setdefault(q[0], [0, 0, 0, 0])
                    a[0] += c and t; a[1] += t; a[2] += c and not t; a[3] += not t
                recs = sorted(per)
                st = stats(recs, per)
                br, res, rel, unc = murphy([pred[q] for q in ks], [truth[q] for q in ks])
                if st['dropH'] or st['dropF']:
                    print('note %s +%d %s: resamples without moved %d, without stayed %d' % (row, k, sub, st['dropH'], st['dropF']))
                lines.append('%s,+%d,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
                    row + ('(possibly_in_sample)' if row == 'STEPB2M' else ''), k, sub, len(recs), st['n_moved'], st['n_stayed'], st['H'], *st['Hci'], st['F'], *st['Fci'],
                    st['dprime'], *st['dci'], br, res, rel, unc))
    open(OO + '/tables/g1_resolution.csv', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('checks', 'ALL OK' if ok_all else 'FAILED')
    for k in POINTS:
        r = {l.split(',')[2]: float(l.split(',')[13]) for l in lines[1:] if l.startswith('A0FIX,+%d,' % k)}
        print('G1 +%d: A0FIX d_lo all %.4f (>0.5?) undecided %.4f (>0?) -> %s' % (
            k, r['all'], r['undecided'], 'HAS RESOLUTION' if r['all'] > 0.5 and r['undecided'] > 0 else 'NO'))
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
