"""VACE-14B robustness row at +0 (CORRECTION 3 item 2: "is F1 only a small-model effect?"; it changes no rule).
On the recordings that have 14B clips (every fourth of the sorted 126, seeds 0-1), compare on the SAME pins and seeds:
  14B video, 1.3B video (seeds 0-1 only), A0, and the read-out on the real t_return frames (the instrument).
Per method: recall on really-moved pins (called moved = p >= 0.5), moved-call rate on pins that stayed, moved Brier.
Paired differences over recordings: 10,000 resamples, default_rng(0); recall and rates are ratios of sums.
  python video14b.py [--v14 T3/video14b_p0.json] [--v13 T3/video13b_s01_p0.json] [--out tables/video14b.csv]
EXPLORATORY (dev set). CPU only.
"""
import argparse, csv, json
import numpy as np

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v14', default=OO + '/T3/video14b_p0.json'); ap.add_argument('--v13', default=OO + '/T3/video13b_s01_p0.json')
    ap.add_argument('--pins', default=OO + '/T2/scores/pins_p0.json'); ap.add_argument('--real', default=OO + '/T3/readout_real.json')
    ap.add_argument('--out', default=OO + '/tables/video14b.csv')
    a = ap.parse_args()
    v14, v13 = json.load(open(a.v14)), json.load(open(a.v13))
    rr = json.load(open(a.real))
    A0 = {'%s|%d' % (o['scene'], int(o['object'])): o for o in json.load(open(a.pins))['pins'] if o['method'] == 'A0'}
    keys = sorted(k for k in v14['p'] if k in v13['p'] and k in A0)
    real = {k: bool(rr['pins'][k.split('|')[0]][k.split('|')[1]]['moved']) for k in keys}
    scenes = sorted({k.split('|')[0] for k in keys})
    y = {k: int(A0[k]['outcome']) for k in keys}
    P = {'VIDEO14B': {k: v14['p'][k] for k in keys}, 'VIDEO13B_s01': {k: v13['p'][k] for k in keys},
         'A0': {k: float(A0[k]['p']) for k in keys}, 'READOUT_REAL': {k: float(real[k]) for k in keys}}
    by = {s: [k for k in keys if k.startswith(s + '|')] for s in scenes}

    def sums(m):  # per recording: (moved called, moved n, stayed called, stayed n, brier sum, n)
        out = []
        for s in scenes:
            ks = by[s]
            mv = [k for k in ks if y[k] == 1]; st = [k for k in ks if y[k] == 0]
            out.append([sum(P[m][k] >= 0.5 for k in mv), len(mv), sum(P[m][k] >= 0.5 for k in st), len(st),
                        sum((P[m][k] - y[k]) ** 2 for k in ks), len(ks)])
        return np.array(out, float)

    S = {m: sums(m) for m in P}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(scenes), size=(10000, len(scenes)))

    def stat(x, which):
        if which == 'recall_moved':
            return x[..., 0].sum(-1) / np.maximum(x[..., 1].sum(-1), 1)
        if which == 'moved_call_rate_stayed':
            return x[..., 2].sum(-1) / np.maximum(x[..., 3].sum(-1), 1)
        return x[..., 4].sum(-1) / np.maximum(x[..., 5].sum(-1), 1)

    rows = []
    for which in ('recall_moved', 'moved_call_rate_stayed', 'brier_moved'):
        for m in P:
            v = stat(S[m], which); b = stat(S[m][idx], which)
            rows.append(dict(quantity=which, row=m, vs='', mean=round(float(v), 4), lo=round(float(np.percentile(b, 2.5)), 4),
                             hi=round(float(np.percentile(b, 97.5)), 4)))
        for m1, m2 in (('VIDEO14B', 'VIDEO13B_s01'), ('READOUT_REAL', 'VIDEO14B'), ('A0', 'VIDEO14B')):
            d = stat(S[m1][idx], which) - stat(S[m2][idx], which)
            rows.append(dict(quantity=which, row=m1, vs=m2, mean=round(float(stat(S[m1], which) - stat(S[m2], which)), 4),
                             lo=round(float(np.percentile(d, 2.5)), 4), hi=round(float(np.percentile(d, 97.5)), 4)))
    meta = dict(recordings=len(scenes), pins=len(keys), moved_pins=int(sum(y.values())), seeds_14b=v14.get('seeds'),
                seeds_13b=v13.get('seeds'), K14_min=min(v14['K_per_pin'][k] for k in keys) if keys else None)
    with open(a.out, 'w', newline='') as f:
        f.write('# VACE-14B robustness row at +0 (EXPLORATORY; changes no rule). %s\n' % json.dumps(meta))
        w = csv.DictWriter(f, fieldnames=['quantity', 'row', 'vs', 'mean', 'lo', 'hi']); w.writeheader(); w.writerows(rows)
    print(json.dumps(meta))
    for r in rows:
        if r['quantity'] == 'recall_moved':
            print(r)


if __name__ == '__main__':
    main()
