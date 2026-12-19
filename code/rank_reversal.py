"""P1.5a (MASTER PLAN addendum A1): rank the rows under three scores of the moved event, at +0, +2, +8:
  movers-only  = Brier over pins that REALLY moved (what a metric that scores only moving objects sees; optimum: "everything moves")
  stayed-only  = Brier over pins that really stayed (optimum: "nothing moves")
  all-object   = Brier over all pins (strictly proper: optimum = the true probability; Brier 1950, Gneiting and Raftery 2007)
Per recording: mean over its pins in the subset; then the mean over recordings (recordings with no pin in the subset are left out).
CIs and rank stability: 10,000 bootstrap resamples of recordings, default_rng(0) (same resamples for every row, so ranks are paired).
Rows: FROZEN, A0, STEPB2M, EGB-T_s0, EGB-L_s0, CMR-T_s0, CMR-L_s0, T-PLATT, CLIMRANK, and VIDEO when scored. Also the two trivial
forecasts ALL-MOVE (p = 1) and NONE-MOVE (p = 0) to show the optima of the one-sided scores.
  python rank_reversal.py   -> tables/rank_reversal.csv, tables/rank_reversal_ranks.csv
"""
import json
import numpy as np

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
ROWS = ['FROZEN', 'A0', 'STEPB2M', 'EGB-T_s0', 'EGB-L_s0', 'CMR-T_s0', 'CMR-L_s0', 'T-PLATT', 'CLIMRANK', 'VIDEO']
SCORES = ('movers_only', 'stayed_only', 'all_object')


def main():
    out = ['point,score,row,n_rec,n_pins,mean,ci_lo,ci_hi,rank,p_rank1,source']
    rk = ['point,score,ranking_by_mean']
    for p in (0, 2, 8):
        pins = json.load(open(OO + '/T2/scores/pins_p%d.json' % p))['pins']
        have = sorted({o['method'] for o in pins})
        rows = [r for r in ROWS if r in have]
        ref = [o for o in pins if o['method'] == 'FROZEN']
        scenes = sorted({o['scene'] for o in ref})
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(scenes), size=(10000, len(scenes)))
        P = {r: {(o['scene'], o['object']): o['p'] for o in pins if o['method'] == r} for r in rows}
        P['ALL-MOVE'] = {(o['scene'], o['object']): 1.0 for o in ref}
        P['NONE-MOVE'] = {(o['scene'], o['object']): 0.0 for o in ref}
        Y = {(o['scene'], o['object']): o['outcome'] for o in ref}
        names = rows + ['ALL-MOVE', 'NONE-MOVE']
        for sc in SCORES:
            sel = {'movers_only': lambda y: y == 1, 'stayed_only': lambda y: y == 0, 'all_object': lambda y: True}[sc]
            keys_by = {s: [k for k in Y if k[0] == s and sel(Y[k])] for s in scenes}
            # each row on its own pins (VIDEO lacks the one unreadable pin, scene_00169 pin 4); the other rows keep all pins
            M, OK, NP = {}, {}, {}
            for r in names:
                v = np.full(len(scenes), np.nan); npins = 0
                for i, s in enumerate(scenes):
                    kk = [k for k in keys_by[s] if k in P[r]]
                    if kk:
                        v[i] = np.mean([(P[r][k] - Y[k]) ** 2 for k in kk]); npins += len(kk)
                M[r], OK[r], NP[r] = v, ~np.isnan(v), npins
            # bootstrap: the same resampled recordings for every row; each row averages over the drawn recordings it has
            B = {}
            for r in names:
                vv = np.where(OK[r], M[r], 0.0)
                cnt = OK[r][idx].sum(1)
                B[r] = vv[idx].sum(1) / np.maximum(cnt, 1)
            mean = {r: float(np.nanmean(M[r])) for r in names}
            order = sorted(rows, key=lambda r: mean[r])
            Bm = np.column_stack([B[r] for r in rows])
            ranks = Bm.argsort(1).argsort(1) + 1
            for j, r in enumerate(rows + ['ALL-MOVE', 'NONE-MOVE']):
                lo, hi = np.percentile(B[r], [2.5, 97.5])
                rank = order.index(r) + 1 if r in order else ''
                p1 = float(np.mean(ranks[:, j] == 1)) if r in rows else ''
                out.append('%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%s,%s,oov2/T2/scores/pins_p%d.json' % (
                    p, sc, r, OK[r].sum(), NP[r], mean[r], lo, hi, rank, ('%.3f' % p1) if p1 != '' else '', p))
            rk.append('%d,%s,%s' % (p, sc, ' < '.join('%s %.4f' % (r, mean[r]) for r in order)))
    open(OO + '/tables/rank_reversal.csv', 'w').write('\n'.join(out) + '\n')
    open(OO + '/tables/rank_reversal_ranks.csv', 'w').write('\n'.join(rk) + '\n')
    print('\n'.join(rk))


if __name__ == '__main__':
    main()
