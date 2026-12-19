"""Card S2 step 2 (role scorer): the common scorer for VIDEO rows. Rules decision.md C1 + C5, copied, not changed:
- s = share of an object's clips (seeds or samples) read as moved. Per-sample H = mean of s over really-moved objects,
  F = mean of s over objects that stayed; pooled over the objects of the COMMON PIN SET = objects present in every compared
  row, in the real-frame read-out (row of kind "real" of the same read-out version) and in truth.
- d-prime = Phi^-1(H') - Phi^-1(F'), H' = (sum s over moved + 0.5)/(n_moved + 1), F' = (sum s over stayed + 0.5)/(n_stayed + 1).
- CIs: bootstrap over recordings, 10,000 resamples, numpy default_rng(0) (one generator per read-out x point x subset, shared by
  all rows, so paired differences use the same resamples for both rows); pooled rates recomputed in each resample;
  percentile 2.5 / 97.5. Resamples with no moved (stayed) object give no H (F) and are dropped for that CI only (as
  g1_resolution.py; counts printed). d-prime is defined in every resample by the correction.
- Majority call (secondary): moved if s >= 0.5; maj_H, maj_F the called-moved shares (and maj_dprime with C1's correction).
- Brier = pooled mean over objects of (s - outcome)^2.
- Paired differences row - reference (manifest "reference", base VACE): dH, dF, dd (per-sample), same resamples.
Truth: FROZEN rows of T2/scores/pins_p{k}.json (outcome; subset "undecided" = split == 'undecided' = not seen moving).
A row is a list of json files (merged; a pin may appear in only one file) in the format of T3/video_s012_p{k}.json
({"p", "K_per_pin"}; pins with K_per_pin < the row's K are not in the row) or, kind "real", of T3/readout_real.json
(s = moved, 0/1). "{k}" in a path is replaced by the point. A row whose file is missing at a point is skipped at that point.
All results are EXPLORATORY; no verdict is written here.
    PYTHONPATH= $B/env/rfr/bin/python score_video.py [--manifest tables/video_rows_manifest.json] [--readouts v1,v2]
Writes the tables named in the manifest ("tables": {readout: path}); refuses to overwrite.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import norm

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
B = 10000


def path(p, k):
    p = p.replace('{k}', str(k))
    return p if p.startswith('/') else OO + '/' + p


def load_row(row, k):
    """-> {(scene, obj): s} or None if a file is missing at this point."""
    files = [path(f, k) for f in row['files']]
    if row.get('points') is not None and k not in row['points']:
        return None
    if not all(os.path.exists(f) for f in files):
        missing = [f for f in files if not os.path.exists(f)]
        print('note: row %s (%s) +%d skipped, missing %s' % (row['name'], row['readout'], k, missing))
        return None
    out = {}
    for f in files:
        d = json.load(open(f))
        if row['kind'] == 'real':
            items = {(s, int(o)): float(v['moved']) for s, dd in d['pins'].items() for o, v in dd.items()
                     if v.get('moved') is not None}
        else:
            K = int(row['K'])
            items = {(x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1])): float(v) for x, v in d['p'].items() if d['K_per_pin'][x] >= K}
        dup = set(items) & set(out)
        assert not dup, ('pin in two files of row', row['name'], list(dup)[:3])
        out.update(items)
    return out


def dprime(sm, nm, sf, ns):
    return norm.ppf((sm + .5) / (nm + 1)) - norm.ppf((sf + .5) / (ns + 1))


def ci(v):
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def per_rec_sums(pred, truth, keys, recs):
    """(n_rec, 8): sum s moved, n moved, sum s stayed, n stayed, maj hits, maj fa, sum (s-o)^2, n."""
    ix = {s: i for i, s in enumerate(recs)}
    X = np.zeros((len(recs), 8))
    for q in keys:
        s, o = pred[q], truth[q]; r = X[ix[q[0]]]
        if o == 1:
            r[0] += s; r[1] += 1; r[4] += s >= 0.5
        else:
            r[2] += s; r[3] += 1; r[5] += s >= 0.5
        r[6] += (s - o) ** 2; r[7] += 1
    return X


def rates(S):
    """S: (..., 8) summed columns -> dict of arrays."""
    with np.errstate(invalid='ignore', divide='ignore'):
        nm, ns = S[..., 1], S[..., 3]
        H = np.where(nm > 0, S[..., 0] / nm, np.nan); F = np.where(ns > 0, S[..., 2] / ns, np.nan)
        mH = np.where(nm > 0, S[..., 4] / nm, np.nan); mF = np.where(ns > 0, S[..., 5] / ns, np.nan)
        return dict(H=H, F=F, d=dprime(S[..., 0], nm, S[..., 2], ns), mH=mH, mF=mF,
                    md=dprime(S[..., 4], nm, S[..., 5], ns), brier=S[..., 6] / S[..., 7])


COLS = ('H', 'F', 'd', 'mH', 'mF', 'md', 'brier')
HEAD = ['readout', 'row', 'point', 'subset', 'n_rec', 'n_pins', 'n_moved', 'n_stayed',
        'H', 'H_lo', 'H_hi', 'F', 'F_lo', 'F_hi', 'dprime', 'd_lo', 'd_hi',
        'maj_H', 'maj_H_lo', 'maj_H_hi', 'maj_F', 'maj_F_lo', 'maj_F_hi', 'maj_dprime', 'maj_d_lo', 'maj_d_hi',
        'brier', 'brier_lo', 'brier_hi', 'vs', 'dH', 'dH_lo', 'dH_hi', 'dF', 'dF_lo', 'dF_hi', 'dd', 'dd_lo', 'dd_hi']


def fmt(x):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else ('%.4f' % x if isinstance(x, float) else str(x))


def score(rows, ref, points, version):
    lines = [','.join(HEAD)]
    for k in points:
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
        truth = {q: float(o['outcome']) for q, o in fr.items()}
        split = {q: o['split'] for q, o in fr.items()}
        data = {}
        for r in rows:
            d = load_row(r, k)
            if d is not None:
                data[r['name']] = d
        reals = [r['name'] for r in rows if r['kind'] == 'real' and r['name'] in data]
        assert len(reals) == 1, ('need exactly one real-frame row per read-out', version, k, reals)
        keys = set(truth)
        for name, d in data.items():
            keys &= set(d)
        keys = sorted(keys)
        print('[%s +%d] truth pins %d; common pin set %d (%d recordings); per row: %s' % (
            version, k, len(truth), len(keys), len({q[0] for q in keys}),
            ', '.join('%s %d (lost from truth %d)' % (n, len(d), len(set(truth) - set(d))) for n, d in data.items())))
        for sub, sel in (('all', lambda q: True), ('undecided', lambda q: split[q] == 'undecided')):
            ks = [q for q in keys if sel(q)]
            recs = sorted({q[0] for q in ks})
            idx = np.random.default_rng(0).integers(0, len(recs), size=(B, len(recs)))
            res = {}
            for name, d in data.items():
                X = per_rec_sums(d, truth, ks, recs)
                pt = rates(X.sum(0)); bs = rates(X[idx].sum(1))
                res[name] = (X, pt, bs)
                drop = (int(np.isnan(bs['H']).sum()), int(np.isnan(bs['F']).sum()))
                if any(drop):
                    print('note %s %s +%d %s: resamples without moved %d, without stayed %d (dropped for H/F CIs)' % (version, name, k, sub, *drop))
            for name in data:
                X, pt, bs = res[name]
                tot = X.sum(0)
                out = [version, name, '+%d' % k, sub, len(recs), len(ks), int(tot[1]), int(tot[3])]
                for c in COLS:
                    out += [float(pt[c]), *ci(bs[c])]
                if name != ref and ref in res:
                    out.append(ref)
                    for c in ('H', 'F', 'd'):
                        out += [float(pt[c] - res[ref][1][c]), *ci(bs[c] - res[ref][2][c])]
                else:
                    out += [''] + [None] * 9
                lines.append(','.join(fmt(x) for x in out))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=OO + '/tables/video_rows_manifest.json')
    ap.add_argument('--readouts', default='', help='comma list (default: every read-out in the manifest tables)')
    a = ap.parse_args()
    M = json.load(open(a.manifest))
    versions = a.readouts.split(',') if a.readouts else list(M['tables'])
    for v in versions:
        dest = path(M['tables'][v], 0)
        if os.path.exists(dest):
            sys.exit('refusing to overwrite ' + dest)
    for v in versions:
        rows = [r for r in M['rows'] if r['readout'] == v]
        lines = score(rows, M['reference'], M.get('points', [0, 2, 8]), v)
        dest = path(M['tables'][v], 0)
        with open(dest, 'x') as f:
            f.write('\n'.join(lines) + '\n')
        print('wrote', dest, len(lines) - 1, 'rows')
        for l in lines:
            c = l.split(',')
            if c[3] == 'all' or c[0] == 'readout':
                print('  ' + ','.join(c[:4] + c[8:17] + c[29:30] + c[36:39]))


if __name__ == '__main__':
    main()
