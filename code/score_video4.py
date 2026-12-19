"""Card RO4: scorer option for read-out v4 (three classes). A copy of code/score_video3.py with the read-out switched to v4
(files T3r4/<row>_p<k>.json written by code/reread4.py, "readout": "v4"); the scoring is decision.md C26a (i), UNCHANGED:
Per object, from its v4 classes on the generated samples (gen) and the v4 class of the REAL return frame of the same recording
(real, field "real" of the T3r4 file, same code):
  truly STAYED objects: e = share of samples whose gen class is not STAYED;   F3 = mean e over stayed objects.
  truly MOVED objects:  h = share of samples with gen = MOVED, or gen = GONE_ALTERED and real = GONE_ALTERED;  H3 = mean h.
  beside: gone/altered share (gen = GONE_ALTERED) on stayed and on moved objects.
  REAL row (real frames): H = share of moved objects whose real class is not STAYED, F = share of stayed objects not STAYED.
  false-alarm limit (C26a i) = REAL F + .03 (printed in column fa_limit).
d-prime = Phi^-1(H') - Phi^-1(F') with H' = (sum h + 0.5)/(n_moved + 1), F' likewise (C1). CIs: bootstrap over recordings,
10,000 resamples, numpy default_rng(0) per point x subset, shared by all rows (paired differences vs the reference row BASE).
Common pin set = truth (FROZEN rows of T2/scores/pins_p{k}.json) & every row's objects with K_per_pin >= the row's K & real class.
Rows: by default the manifest's v2 video rows (names and K) read from T3r4/<name>_p{k}.json; or --rows NAME=PATH:K,...
EXPLORATORY; no verdict is written here.
    python score_video4.py [--rows ...] [--points 0,2,8] [--out tables/video_rows_r4.csv]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import norm

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
B = 10000
READOUT = 'v4'


def path(p, k):
    p = p.replace('{k}', str(k))
    return p if p.startswith('/') else OO + '/' + p


def dprime(sm, nm, sf, ns):
    return norm.ppf((sm + .5) / (nm + 1)) - norm.ppf((sf + .5) / (ns + 1))


def ci(v):
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def object_values(gen, real, truth):
    """-> (score, gone share) for one object: score = h (moved) or e (stayed) as defined in the module doc."""
    g = np.array([c == 'GONE_ALTERED' for c in gen], float)
    if truth == 1:
        h = np.array([c == 'MOVED' or (c == 'GONE_ALTERED' and real == 'GONE_ALTERED') for c in gen], float)
        return h.mean(), g.mean()
    return np.array([c != 'STAYED' for c in gen], float).mean(), g.mean()


def per_rec_sums(vals, truth, keys, recs):
    """(n_rec, 6): sum h, n moved, sum e, n stayed, sum gone on moved, sum gone on stayed."""
    ix = {s: i for i, s in enumerate(recs)}
    X = np.zeros((len(recs), 6))
    for q in keys:
        v, gsh = vals[q]; r = X[ix[q[0]]]
        if truth[q] == 1:
            r[0] += v; r[1] += 1; r[4] += gsh
        else:
            r[2] += v; r[3] += 1; r[5] += gsh
    return X


def rates(S):
    with np.errstate(invalid='ignore', divide='ignore'):
        nm, ns = S[..., 1], S[..., 3]
        return dict(H3=np.where(nm > 0, S[..., 0] / nm, np.nan), F3=np.where(ns > 0, S[..., 2] / ns, np.nan),
                    d=dprime(S[..., 0], nm, S[..., 2], ns),
                    gone_moved=np.where(nm > 0, S[..., 4] / nm, np.nan), gone_stayed=np.where(ns > 0, S[..., 5] / ns, np.nan))


COLS = ('H3', 'F3', 'd', 'gone_moved', 'gone_stayed')
HEAD = ['readout', 'row', 'point', 'subset', 'n_rec', 'n_pins', 'n_moved', 'n_stayed'] + \
       [x for c in COLS for x in (c, c + '_lo', c + '_hi')] + ['fa_limit', 'vs', 'dH3', 'dH3_lo', 'dH3_hi', 'dF3', 'dF3_lo', 'dF3_hi',
                                                              'dd', 'dd_lo', 'dd_hi']


def fmt(x):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else ('%.4f' % x if isinstance(x, float) else str(x))


def load(rowspec, k):
    name, p, K = rowspec
    f = path(p, k)
    if not os.path.exists(f):
        print('note: row %s +%d skipped, missing %s' % (name, k, f)); return None
    d = json.load(open(f))
    assert d.get('readout') == READOUT, f
    gen = {(x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1])): v for x, v in d['per_sample'].items() if d['K_per_pin'][x] >= K}
    real = {(x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1])): v for x, v in d['real'].items()}
    return gen, real


def score(rows, ref, points):
    lines = [','.join(HEAD)]
    for k in points:
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
        truth = {q: float(o['outcome']) for q, o in fr.items()}; split = {q: o['split'] for q, o in fr.items()}
        data = {}
        for r in rows:
            x = load(r, k)
            if x is not None:
                data[r[0]] = x
        if not data:
            continue
        reals = [x[1] for x in data.values()]
        real = dict(reals[0])
        for rr_ in reals[1:]:   # the real class is computed by the same code on the same frame: it must agree across rows
            bad = [q for q in set(real) & set(rr_) if real[q] != rr_[q]]
            assert not bad, ('real classes differ between rows', bad[:3])
            real.update(rr_)
        keys = set(truth) & set(real)
        for name, (gen, _) in data.items():
            keys &= set(gen)
        keys = sorted(keys)
        print('[%s +%d] truth pins %d; common pin set %d (%d recordings)' % (READOUT, k, len(truth), len(keys), len({q[0] for q in keys})))
        vals = {'REAL': {q: (float(real[q] != 'STAYED'), float(real[q] == 'GONE_ALTERED')) for q in keys}}
        for name, (gen, _) in data.items():
            vals[name] = {q: object_values(gen[q], real[q], truth[q]) for q in keys}
        for sub, sel in (('all', lambda q: True), ('undecided', lambda q: split[q] == 'undecided')):
            ks = [q for q in keys if sel(q)]; recs = sorted({q[0] for q in ks})
            if not recs:
                continue
            idx = np.random.default_rng(0).integers(0, len(recs), size=(B, len(recs)))
            res = {}
            for name, V in vals.items():
                X = per_rec_sums(V, truth, ks, recs)
                res[name] = (X, rates(X.sum(0)), rates(X[idx].sum(1)))
            fa_limit = float(res['REAL'][1]['F3']) + 0.03
            for name in vals:
                X, pt, bs = res[name]; tot = X.sum(0)
                out = [READOUT, name, '+%d' % k, sub, len(recs), len(ks), int(tot[1]), int(tot[3])]
                for c in COLS:
                    out += [float(pt[c]), *ci(bs[c])]
                out.append(fa_limit)
                if name not in (ref, 'REAL') and ref in res:
                    out.append(ref)
                    for c in ('H3', 'F3', 'd'):
                        out += [float(pt[c] - res[ref][1][c]), *ci(bs[c] - res[ref][2][c])]
                else:
                    out += [''] + [None] * 9
                lines.append(','.join(fmt(x) for x in out))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=OO + '/tables/video_rows_manifest.json')
    ap.add_argument('--rows', default='', help='NAME=PATH:K,... (PATH may contain {k}); default: manifest v2 video rows from T3r4')
    ap.add_argument('--points', default=''); ap.add_argument('--out', default=OO + '/tables/video_rows_r4.csv')
    a = ap.parse_args()
    M = json.load(open(a.manifest))
    if a.rows:
        rows = []
        for x in a.rows.split(','):
            n, rest = x.split('=', 1); p, K = rest.rsplit(':', 1); rows.append((n, p, int(K)))
    else:
        rows = [(r['name'], 'T3r4/%s_p{k}.json' % r['name'], int(r['K'])) for r in M['rows'] if r['readout'] == 'v2' and r['kind'] == 'video']
    points = [int(x) for x in a.points.split(',')] if a.points else M.get('points', [0, 2, 8])
    if os.path.exists(a.out):
        sys.exit('refusing to overwrite ' + a.out)
    lines = score(rows, M['reference'], points)
    with open(a.out, 'x') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', a.out, len(lines) - 1, 'rows')
    for l in lines:
        c = l.split(',')
        if c[0] == 'readout' or c[3] == 'all':
            print('  ' + ','.join(c[:8] + c[8:14] + c[17:23] + c[23:24]))


if __name__ == '__main__':
    main()
