"""V20 part 2: re-read 12 random clips per (row, point) with frozen readout4; own C26a(i) scorer for the subset rows."""
import hashlib, json, os, sys
import numpy as np
from scipy.stats import norm

B_ = '/pscratch/sd/b/bobby/rfr_b'
OO = B_ + '/oov2'
assert not any(k.startswith('RFR_') for k in os.environ)
sys.path.insert(0, OO + '/code')
sys.path.insert(1, B_ + '/deps/code/released-from-rest/results/render_test/e3_readout')
sys.path.insert(2, B_ + '/deps/code/released-from-rest/src')
assert hashlib.sha256(open(OO + '/code/readout4.py', 'rb').read()).hexdigest() == \
    '5e8782b545cff02aeea0dee3c914eb3073b7eff3e8a53b5b8dfe44e66abbc6ac'
NUM = ('s0', 's_best', 'disp', 'new', 'tab', 'dn', 'dxw_top', 's0_top', 'occ0')
TASKS = [('VACE14B', 0, OO + '/jobs/run_b14/clips14b'), ('WANI2V14B', 0, OO + '/jobs/run_base3/WANI2V14B/clips'),
         ('WANI2V14B', 2, OO + '/jobs/run_base3/WANI2V14B/clips'), ('COGVX5BI2V', 0, OO + '/jobs/run_base3/COGVX5BI2V/clips'),
         ('COGVX5BI2V', 2, OO + '/jobs/run_base3/COGVX5BI2V/clips')]
DO_READ = '--noread' not in sys.argv


def key(x):
    s, o = x.rsplit('|', 1); return (s, int(o))


# ---------------- re-read
if DO_READ:
    import readout4 as R4
    from PIL import Image
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    rr = json.load(open(OO + '/T3/readout_real.json'))
    rng = np.random.default_rng(20)
    for row, k, root in TASKS:
        d = json.load(open(OO + '/T3r4/%s_p%d.json' % (row, k)))
        recs = sorted({key(x)[0] for x in d['per_sample']})
        units = [(s, j) for s in recs for j in range(len(d['seeds']))]
        pick = rng.choice(len(units), 12, replace=False)
        nobj = ncls = nnum = nreal = 0; worst = 0.0; diffs = []
        for u in sorted(pick):
            sc, j = units[u]; seed = d['seeds'][j]; fr = rr['frames'][sc]
            pins = sorted(int(x) for x in rr['pins'][sc])
            seq = g.Seq(sc); A = sm.Cam(seq, fr['camera'], fr['t_turn'])
            f = '%s/p%d/%s/seed%s/readout_frame.png' % (root, k, sc.replace('/', '__'), seed)
            assert os.path.exists(os.path.dirname(f) + '/FINISHED')
            F = np.array(Image.open(f))[..., :3]
            o, _ = R4.read4(F, A, pins)
            Rf = sm.Cam(seq, fr['camera'], fr['t_return']); orl, _ = R4.read4(Rf.rgb, A, pins)
            for p in pins:
                x = '%s|%d' % (sc, p)
                if x not in d['per_sample']:
                    continue
                nobj += 1
                ncls += o[p]['cls'] != d['per_sample'][x][j]
                nreal += orl[p]['cls'] != d['real'][x]
                dv = max(abs(float(o[p][q]) - float(v)) for q, v in zip(NUM, d['numbers'][x][j]))
                worst = max(worst, dv); nnum += dv > 1e-6
            diffs.append('%s/s%s' % (sc.split('_')[-1], seed))
        print('REREAD %s +%d units(rec idx in row list / seed): %s; objects %d; class differs %d; real class differs %d; '
              'numbers differ >1e-6 %d (max |diff| %.2e)' % (row, k, ' '.join(diffs), nobj, ncls, nreal, nnum, worst), flush=True)

# ---------------- own scorer (C26a i)
B = 10000


def load(name, k, K):
    d = json.load(open(OO + '/T3r4/%s_p%d.json' % (name, k)))
    gen = {key(x): v for x, v in d['per_sample'].items() if d['K_per_pin'][x] >= K}
    real = {key(x): v for x, v in d['real'].items()}
    return gen, real


def score(row, k, K):
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
    fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
    truth = {q: int(o['outcome']) for q, o in fr.items()}
    gB, rB = load('BASE', k, 3); gR, rR = load(row, k, K)
    assert all(rB[q] == rR[q] for q in set(rB) & set(rR))
    real = dict(rB); real.update(rR)
    keys = sorted(set(truth) & set(real) & set(gB) & set(gR))
    allrecs = sorted({q[0] for q in gB})
    res = {}
    for sub in ('all', 'undecided'):
        ks = [q for q in keys if sub == 'all' or fr[q]['split'] == 'undecided']
        recs = sorted({q[0] for q in ks}); ri = {s: i for i, s in enumerate(recs)}
        idx = np.random.default_rng(0).integers(0, len(recs), size=(B, len(recs)))
        out = {}
        for nm, gen in (('REAL', None), ('BASE', gB), (row, gR)):
            X = np.zeros((len(recs), 4))
            for q in ks:
                if gen is None:
                    v = float(real[q] != 'STAYED')
                elif truth[q] == 1:
                    v = np.mean([c == 'MOVED' or (c == 'GONE_ALTERED' and real[q] == 'GONE_ALTERED') for c in gen[q]])
                else:
                    v = np.mean([c != 'STAYED' for c in gen[q]])
                r = X[ri[q[0]]]
                if truth[q] == 1:
                    r[0] += v; r[1] += 1
                else:
                    r[2] += v; r[3] += 1
            def rates(S):
                return S[..., 0] / S[..., 1], S[..., 2] / S[..., 3], \
                    norm.ppf((S[..., 0] + .5) / (S[..., 1] + 1)) - norm.ppf((S[..., 2] + .5) / (S[..., 3] + 1))
            out[nm] = (rates(X.sum(0)), rates(X[idx].sum(1)))
        ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
        (h, f, dd), (hb, fb, db) = out[row]
        (h0, f0, d0), (hb0, fb0, db0) = out['BASE']
        nm_ = sum(truth[q] for q in ks)
        line = ('%s +%d %s: n_rec %d objects %d (moved %d stayed %d) H3 %.4f [%.4f,%.4f] F3 %.4f [%.4f,%.4f] d %.4f [%.4f,%.4f] | '
                'BASE d %.4f | dd %.4f [%.4f,%.4f] dH3 %.4f [%.4f,%.4f] dF3 %.4f [%.4f,%.4f] | REAL F %.4f' % (
                    row, k, sub, len(recs), len(ks), nm_, len(ks) - nm_, h, *ci(hb), f, *ci(fb), dd, *ci(db), d0,
                    dd - d0, *ci(db - db0), h - h0, *ci(hb - hb0), f - f0, *ci(fb - fb0), out['REAL'][0][1]))
        print(line)
        res[sub] = dict(n_rec=len(recs), n=len(ks), H3=h, F3=f, d=dd, dd=dd - d0, dH3=h - h0, dF3=f - f0,
                        H3_lo=ci(hb)[0], H3_hi=ci(hb)[1], F3_lo=ci(fb)[0], F3_hi=ci(fb)[1], d_lo=ci(db)[0], d_hi=ci(db)[1],
                        dd_lo=ci(db - db0)[0], dd_hi=ci(db - db0)[1])
    rows_recs = sorted({q[0] for q in keys}); pos = [allrecs.index(s) for s in rows_recs]
    st = sorted({b - a for a, b in zip(pos, pos[1:])})
    print('   recordings: %d of %d; positions in sorted BASE list: first %s, steps %s, residues mod 2 %s, mod 4 %s' % (
        len(pos), len(allrecs), pos[:6], st, sorted({p % 2 for p in pos}), sorted({p % 4 for p in pos})))
    return res


import csv
tab = list(csv.DictReader(open(OO + '/tables/video_rows_r4.csv')))
for row, k, _ in TASKS:
    res = score(row, k, 2)
    for sub, r in res.items():
        t = [x for x in tab if x['row'] == row and x['point'] == '+%d' % k and x['subset'] == sub]
        assert len(t) == 1, (row, k, sub, len(t))
        t = t[0]
        mx = max(abs(float(t[c]) - r[c]) for c in ('H3', 'H3_lo', 'H3_hi', 'F3', 'F3_lo', 'F3_hi', 'd', 'd_lo', 'd_hi', 'dd', 'dd_lo', 'dd_hi', 'dH3', 'dF3'))
        print('   TABLE %s +%d %s: n_rec %s/%d n %s/%d max|diff| %.5f' % (row, k, sub, t['n_rec'], r['n_rec'], t['n_pins'], r['n'], mx))
