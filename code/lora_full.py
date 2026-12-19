"""Method d (LORA-OOV) FULL rule, methods/d_lora.md W1-W3 with A5/A6. Session B, 2026-12-10. Written and synthetic-tested BEFORE any
fold 1-4 clip is read.
Inputs (all TRAIN dev, 126 recordings):
  LoRA  : T3/lora_full_f{K}_p{k}.json, K = 0..4 (e3_curve.py read --out jobs/run_lora/fK/clips_LORA_fK --seeds 0,1,2), merged so
          that each recording comes from the LoRA that held out its layout fold (cross-fitted).
  base  : T3/video_s012_p{k}.json (plain VACE-1.3B, J's clips, seeds 0-2).
  real  : T3/readout_real.json (the same read-out on the real return frame).
  truth and pose rows: T2/scores/pins_p{k}.json (FROZEN row: outcome, split; 'brier' = moved Brier of T-PLATT, CLIMRANK, FROZEN).
Pin set at each point (A6): pins read in all 3 seeds by both LoRA and base and readable by the real-frame read-out; every row
(LoRA, base, pose baselines) is scored on exactly these pins. p = share of the 3 seeds read as moved.
Strongest baseline per point (score.py convention): lowest mean over recordings of the per-recording moved Brier among T-PLATT
(A0 recalibrated), CLIMRANK, FROZEN, on that pin set.
  W1: +8 moved Brier: LoRA - strongest <= +0.01 (mean) AND LoRA - base CI (paired bootstrap over recordings) entirely below -0.01.
  W2: +0 and +2 moved Brier: LoRA - strongest non-inferior at margin 0.01: p = (1 + #{bootstrap mean >= 0.01}) / (1 + B), Holm
      over the two points at 0.05, both rejected.
  W3 (A6): with m_X = mean over recordings of the per-recording quantity of row X, D = |m_LoRA - m_real| - |m_base - m_real|,
      computed on the same 10,000 bootstrap resamples of recordings; holds if the CI of D is entirely below 0, at both
      (a) +0 recall of really-moved pins (per recording: share of its really-moved pins with p >= 0.5; real: its 0/1 call), and
      (b) +8 survivors moved-call rate (per recording: mean p over its survivor pins; real: mean of its 0/1 calls).
  GO = W1 and W2 and W3. Guards -> VOID: a held-out recording in its LoRA's training list; a clip made with another fold's
  adapter; fewer than all dev recordings x seeds 0-2 at any point.
  python lora_full.py                      -> tables/lora_full.csv, T2/scores/decision_d_full.json
  python lora_full.py --synthetic base|truth|real   (LoRA replaced by base / truth / real-frame calls; writes to the scratchpad)
Bootstrap: harness.boot (10,000, default_rng(0))."""
import argparse
import json
import os
import numpy as np
from v3 import harness as H

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
POINTS = (0, 2, 8)
NS = 3
POSE = ('T-PLATT', 'CLIMRANK', 'FROZEN')


def read_p(path):
    d = json.load(open(path))
    return {k: v for k, v in d['p'].items() if d['K_per_pin'][k] == NS}, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--synthetic', choices=['base', 'truth', 'real'])
    ap.add_argument('--outdir', default='/tmp/claude-115815/s/493613196452/scratchpad')
    a = ap.parse_args()
    fold = json.load(open(FOLDS))['fold']
    R = json.load(open(OO + '/T3/readout_real.json'))['pins']
    guard, data = {}, {}
    for k in POINTS:
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        truth = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
        pose = {m: {(o['scene'], int(o['object'])): o['brier'] for o in P if o['method'] == m} for m in POSE}
        dev = sorted({s for s, _ in truth})
        b0, _ = read_p(OO + '/T3/video_s012_p%d.json' % k)
        base = {(x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1])): v for x, v in b0.items()}
        real = {(s, int(o)): float(v['moved']) for s, d in R.items() for o, v in d.items()}
        if a.synthetic:
            lora = {'base': dict(base), 'truth': {q: float(truth[q]['outcome']) for q in truth}, 'real': dict(real)}[a.synthetic]
        else:
            lora, seen = {}, {}
            for K in range(5):
                lp, raw = read_p(OO + '/T3/lora_full_f%d_p%d.json' % (K, k))
                train = set(open(OO + '/jobs/run_lora/f%d/adapter/train_scenes.txt' % K).read().split())
                for x, v in lp.items():
                    s, o = x.rsplit('|', 1)
                    assert fold[s] == K, ('recording from the wrong fold', s, K)
                    assert s not in train, ('held-out recording in the training list', s, K)
                    lora[(s, int(o))] = v; seen.setdefault(s, set()).add(K)
                cd = OO + '/' + raw['clips'] if not raw['clips'].startswith('/') else raw['clips']
                for sd_ in sorted(os.listdir(cd)):
                    for sdx in range(NS):
                        m = json.load(open('%s/%s/seed%d/meta.json' % (cd, sd_, sdx)))
                        assert m['lora'].endswith('/f%d/adapter/final' % K) and m['row'] == 'LORA_f%d' % K, ('adapter mismatch', sd_, K)
            missing = [s for s in dev if s not in seen]
            guard['+%d' % k] = dict(recordings=len(seen), dev=len(dev), missing=missing[:5], n_missing=len(missing))
            if missing:
                print('VOID: +%d recordings without LoRA clips: %d' % (k, len(missing)))
        keys = sorted(set(lora) & set(base) & set(real) & set(truth))
        data[k] = dict(keys=keys, lora=lora, base=base, real=real, truth=truth, pose=pose)
        print('+%d pins %d (truth %d) recordings %d' % (k, len(keys), len(truth), len({s for s, _ in keys})))
    void = any(g['n_missing'] for g in guard.values())

    def per_rec(k, f, sel=lambda q: True):
        d = {}
        for q in data[k]['keys']:
            if sel(q):
                d.setdefault(q[0], []).append(f(q))
        return {s: float(np.mean(v)) for s, v in d.items()}

    def brier(k, row):
        D = data[k]
        if row in POSE:
            return per_rec(k, lambda q: D['pose'][row][q])
        src = D[{'LORA': 'lora', 'BASE': 'base'}[row]]
        return per_rec(k, lambda q: (src[q] - D['truth'][q]['outcome']) ** 2)

    def paired(A, B):
        S = sorted(set(A) & set(B)); d = np.array([A[s] - B[s] for s in S]); bs = H.boot(d)
        return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(S),
                    a=float(np.mean([A[s] for s in S])), b=float(np.mean([B[s] for s in S]))), bs

    rows = ['test,point,a,b,n_rec,mean_a,mean_b,diff,lo,hi,extra']
    strongest = {}
    for k in POINTS:
        means = {m: np.mean(list(brier(k, m).values())) for m in POSE}
        strongest[k] = min(means, key=means.get)
        print('+%d strongest pose baseline %s (%s)' % (k, strongest[k], ', '.join('%s %.4f' % (m, v) for m, v in means.items())))
    w1a, _ = paired(brier(8, 'LORA'), brier(8, strongest[8]))
    w1b, _ = paired(brier(8, 'LORA'), brier(8, 'BASE'))
    W1 = w1a['mean'] <= 0.01 and w1b['hi'] < -0.01
    rows += ['W1_vs_strongest,8,LORA,%s,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,mean<=+0.01' % (strongest[8], w1a['n'], w1a['a'], w1a['b'], w1a['mean'], w1a['lo'], w1a['hi']),
             'W1_vs_base,8,LORA,BASE,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,hi<-0.01' % (w1b['n'], w1b['a'], w1b['b'], w1b['mean'], w1b['lo'], w1b['hi'])]
    ps, w2 = [], []
    for k in (0, 2):
        r, bs = paired(brier(k, 'LORA'), brier(k, strongest[k]))
        ps.append((1 + np.sum(bs >= 0.01)) / (1 + len(bs))); w2.append(r)
    rej = [False, False]
    o = np.argsort(ps)
    for rk, i in enumerate(o):
        if ps[i] <= 0.05 / (len(ps) - rk):
            rej[i] = True
        else:
            break
    W2 = all(rej)
    for k, r, p_, rj in zip((0, 2), w2, ps, rej):
        rows.append('W2_noninf,%d,LORA,%s,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,p=%.4f holm_rejected=%s' % (k, strongest[k], r['n'], r['a'], r['b'], r['mean'], r['lo'], r['hi'], p_, rj))
    w3 = {}
    for name, k, sel, f in (('recall_really_moved', 0, lambda D: (lambda q: D['truth'][q]['outcome'] == 1), lambda src: (lambda q: float(src[q] >= 0.5))),
                            ('survivor_moved_call', 8, lambda D: (lambda q: D['truth'][q]['split'] == 'undecided'), lambda src: (lambda q: src[q]))):
        D = data[k]
        L = per_rec(k, f(D['lora']), sel(D)); B = per_rec(k, f(D['base']), sel(D)); Rr = per_rec(k, lambda q: D['real'][q], sel(D))
        S = sorted(set(L) & set(B) & set(Rr))
        X = np.array([[L[s], B[s], Rr[s]] for s in S])
        bs = H.boot(X)                                     # (B, 3) resampled means, same resamples for the three rows
        stat = lambda m: abs(m[..., 0] - m[..., 2]) - abs(m[..., 1] - m[..., 2])
        m = X.mean(axis=0); dd = float(stat(m)); dist = stat(bs)
        lo, hi = float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))
        w3[name] = hi < 0
        rows.append('W3_%s,%d,LORA,BASE,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,real=%.4f |gapLoRA|-|gapBase| hi<0' % (name, k, len(S), m[0], m[1], dd, lo, hi, m[2]))
    W3 = all(w3.values())
    # secondaries (no decision role)
    for k in POINTS:
        r, _ = paired(brier(k, 'LORA'), brier(k, 'BASE'))
        rows.append('sec_brier_vs_base,%d,LORA,BASE,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,' % (k, r['n'], r['a'], r['b'], r['mean'], r['lo'], r['hi']))
        D = data[k]
        for nm, sel in (('stayed_call', lambda q, D=D: D['truth'][q]['outcome'] == 0), ('recall', lambda q, D=D: D['truth'][q]['outcome'] == 1)):
            A = per_rec(k, lambda q, D=D: float(D['lora'][q] >= 0.5), sel); B_ = per_rec(k, lambda q, D=D: float(D['base'][q] >= 0.5), sel)
            if A:
                r, _ = paired(A, B_)
                rows.append('sec_%s,%d,LORA,BASE,%d,%.4f,%.4f,%+.4f,%+.4f,%+.4f,' % (nm, k, r['n'], r['a'], r['b'], r['mean'], r['lo'], r['hi']))
    verdict = 'VOID (guard)' if void else ('GO' if (W1 and W2 and W3) else 'NO-GO')
    res = dict(rule='methods/d_lora.md W1-W3 (A5, A6)', synthetic=a.synthetic, guard=guard, strongest=strongest,
               W1=dict(ok=bool(W1), vs_strongest=w1a, vs_base=w1b), W2=dict(ok=bool(W2), p=[float(x) for x in ps], rejected=rej, tests=w2),
               W3=dict(ok=bool(W3), parts=w3), verdict=verdict + ' (EXPLORATORY)')
    if a.synthetic:
        open(a.outdir + '/lora_full_synth_%s.csv' % a.synthetic, 'w').write('\n'.join(rows) + '\n')
    else:
        open(OO + '/tables/lora_full.csv', 'w').write('\n'.join(rows) + '\n')
        json.dump(res, open(OO + '/T2/scores/decision_d_full.json', 'w'), indent=1, default=float)
    print('\n'.join(rows))
    print('W1', W1, 'W2', W2, 'W3', w3, '->', res['verdict'])


if __name__ == '__main__':
    main()
