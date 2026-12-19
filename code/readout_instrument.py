"""Instrument check for F1 (CORRECTION 3 item 4a): the E3 read-out on the REAL camera-A t_return frames (already read out by
readout_real.py; reference = camera A's t_turn frame), reported at +0, +2, +8 by split:
  recall on really-moved pins = share of pins with outcome 1 that the read-out calls moved;
  moved-call rate             = share of pins the read-out calls moved (for survivors this is the instrument's own "real rate").
Bootstrap over recordings (harness H.boot: 10,000 resamples, default_rng(0)), ratio of sums.
Writes tables/readout_instrument.csv and logs/readout_instrument.json. No video is read here.
    PYTHONPATH=<harness> python readout_instrument.py
"""
import json
import numpy as np
from v3 import harness as H

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'


def main():
    rr = json.load(open(OO + '/T3/readout_real.json'))
    read = {(s, int(k)): v for s, d in rr['pins'].items() for k, v in d.items()}
    out, L = {}, ['point,split,quantity,n_pins,n_rec,value,ci_lo,ci_hi,source']
    for p in (0, 2, 8):
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % p))
        split = {(o['scene'], int(o['object'])): o['split'] for o in P['pins'] if o['method'] == 'FROZEN'}
        truth = {(o['scene'], int(o['object'])): o['outcome'] for o in P['pins'] if o['method'] == 'FROZEN'}
        for k, v in read.items():                      # the read-out's truth field is the curve outcome; check it agrees
            assert v['truth'] == truth[k], k
        for sub in ('all', 'undecided', 'visible'):
            keys = [k for k in read if sub == 'all' or split[k] == sub]
            for q in ('recall_moved', 'moved_call_rate'):
                ks = [k for k in keys if truth[k] == 1] if q == 'recall_moved' else keys
                sc = sorted({k[0] for k in ks})
                if not ks:
                    continue
                X = np.zeros((len(sc), 2))
                for k in ks:
                    i = sc.index(k[0]); X[i, 0] += read[k]['moved']; X[i, 1] += 1
                bs = H.boot(X)
                r = bs[:, 0] / bs[:, 1]
                val = X[:, 0].sum() / X[:, 1].sum()
                lo, hi = float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))
                out['%d|%s|%s' % (p, sub, q)] = dict(n_pins=len(ks), n_rec=len(sc), value=float(val), lo=lo, hi=hi)
                L.append('%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,oov2/T3/readout_real.json + oov2/T2/scores/pins_p%d.json (code/readout_instrument.py)' % (
                    p, 'survivors' if sub == 'undecided' else 'movers' if sub == 'visible' else 'all', q, len(ks), len(sc), val, lo, hi, p))
    open(OO + '/tables/readout_instrument.csv', 'w').write('\n'.join(L) + '\n')
    json.dump(out, open(OO + '/logs/readout_instrument.json', 'w'), indent=1)
    print('\n'.join(L))


main()
