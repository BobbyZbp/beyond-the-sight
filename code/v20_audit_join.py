"""V20 (verifier) part 1: join the blind labels of PA3 (parts A and B; design decision.md C45) with the truth, the read-out v4
calls (seed 0 / sample 0, T3r4/<row>_p0.json index 0) and, for T0_SYS, the sampled STATE of sample 0 (sys/belief3/SYS).
Recording bootstrap 10,000, numpy default_rng(0) per row. Prints the V20 numbers and writes tables/blind_audit_shares.csv
(new file only; refuses to overwrite).
    OMP_NUM_THREADS=2 PYTHONPATH= $B/env/rfr/bin/python code/v20_audit_join.py
"""
import csv, json, os, sys, hashlib
import numpy as np
from collections import Counter

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FA = OO + '/probes/final_audit/'
OUT = OO + '/tables/blind_audit_shares.csv'
sys.path.insert(0, OO + '/code')
B = 10000
if os.path.exists(OUT):
    sys.exit('refusing to overwrite ' + OUT)

# ---- hashes
want = {}
for l in open(FA + 'HASHES.txt'):
    p = l.split()
    if len(p) >= 2:
        want[p[1]] = p[0]
HASH_OK = {}
for f, h in want.items():
    got = hashlib.sha256(open(FA + f, 'rb').read()).hexdigest()
    HASH_OK[f] = got == h
    print('HASH', f, 'OK' if got == h else 'MISMATCH ' + got)
assert all(HASH_OK.values())

rd = lambda f: list(csv.DictReader(open(FA + f)))
labA = {r['sheet']: r for r in rd('labels_partA_blind.csv')}
labB = {r['sheet']: r for r in rd('labels_partB_blind.csv')}
idxA = rd('partA_index.csv'); idxB = rd('index_partB.csv')
assert set(labA) == {r['sheet'] for r in idxA} and len(labA) == len(idxA)
assert set(labB) == {r['sheet'] for r in idxB} and len(labB) == len(idxB)
L = {}   # (row, scene, obj) -> (label, note)
for idx, lab in ((idxA, labA), (idxB, labB)):
    for r in idx:
        k = (r['row'], r['scene'], int(r['object']))
        assert k not in L
        L[k] = (lab[r['sheet']]['label'], lab[r['sheet']]['note'])
ROWS = ['REAL', 'BASE', 'T0_SYS', 'P1', 'VACE14B', 'COGVX5BI2V']
LABELLER = {'REAL': 'A', 'BASE': 'A', 'T0_SYS': 'A', 'P1': 'B', 'VACE14B': 'B', 'COGVX5BI2V': 'B'}
for row in ROWS:
    ks = [k for k in L if k[0] == row]
    print('JOIN', row, 'objects', len(ks), 'recordings', len({k[1] for k in ks}), dict(Counter(L[k][0] for k in ks)))

# ---- truth
P = json.load(open(OO + '/T2/scores/pins_p0.json'))['pins']
fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
truth = {q: int(o['outcome']) for q, o in fr.items()}; fell = {q: int(o['fell']) for q, o in fr.items()}
# ---- v4 calls (index 0 = seed 0 / sample 0; all K full, checked below)
T3 = {}
for row in ROWS:
    name = 'BASE' if row == 'REAL' else row
    d = json.load(open(OO + '/T3r4/%s_p0.json' % name))
    assert d['seeds'][0] == '0'
    T3[row] = d
real_call = {}
for row in ROWS:
    for x, v in T3[row]['real'].items():
        q = (x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1]))
        assert real_call.get(q, v) == v
        real_call[q] = v


def v4call(row, q):
    if row == 'REAL':
        return real_call.get(q)
    x = '%s|%d' % q
    d = T3[row]
    if x not in d['per_sample']:
        return None
    assert d['K_per_pin'][x] == len(d['seeds'])
    return d['per_sample'][x][0]


# ---- T0_SYS sampled state (sample 0), own 2 cm / 45 deg rule against the sealed turn pose
import egb as E
its = E.items_for(0)


def qR(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def moved(pt, qt, pr, qr):
    disp = np.linalg.norm(np.asarray(pr) - np.asarray(pt))
    Rr = qR(qr) @ qR(qt).T
    c = np.clip(Rr[2, 2], -1, 1); tilt = np.degrees(np.arccos(c))
    if not np.isfinite(tilt):
        tilt = 0.0
    return int(disp > 0.02 or tilt > 45), int(tilt > 45)


state = {}; chk = [0, 0]
for sc in sorted({k[1] for k in L if k[0] == 'T0_SYS'}):
    it = its[sc]; t = np.load(it['sealed']); z = np.load(OO + '/sys/belief3/SYS/p0/%s_K4.npz' % it['item'])
    ids = [int(o) for o in t['object_ids']]
    for o in [int(x) for x in z['objects']]:
        k = ids.index(o)
        state[(sc, o)] = moved(t['turn_position'][k], t['turn_quaternion'][k], z['position'][0, k], z['quaternion'][0, k])
        y, f_ = moved(t['turn_position'][k], t['turn_quaternion'][k], t['return_position'][k], t['return_quaternion'][k])
        chk[0] += (y == truth[(sc, o)] and f_ == fell[(sc, o)]); chk[1] += 1
print('own 2cm/45deg rule vs truth file outcome+fell: %d/%d' % tuple(chk))

# ---- pass 2
p2 = {}
cA = {r['clip']: r for r in rd('partA_clip_index.csv')}
for r in rd('pass2_partA_blind.csv'):
    c = cA[r['clip']]; p2[(c['row'], c['scene'])] = r['n_lying']
fB = {r['frame']: r for r in rd('frames_index_partB.csv')}
for r in rd('pass2_partB_blind.csv'):
    c = fB[r['frame']]; p2[(c['row'], c['scene'])] = r['n_lying_recognisable']
bad = {k: v for k, v in p2.items() if not v.strip().isdigit()}
print('pass2 entries', len(p2), 'non-integer', bad)


def ci(v):
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def share_fn(recs, keys, num, den):
    ri = {s: i for i, s in enumerate(recs)}
    N = np.zeros(len(recs)); D = np.zeros(len(recs))
    for q in keys:
        if den(q):
            D[ri[q[0]]] += 1; N[ri[q[0]]] += bool(num(q))
    return N, D


def stat(N, D, idx):
    with np.errstate(invalid='ignore', divide='ignore'):
        bs = N[idx].sum(1) / D[idx].sum(1)
    lo, hi = ci(bs)
    p = N.sum() / D.sum() if D.sum() else np.nan
    return p, lo, hi, int(N.sum()), int(D.sum()), int((D > 0).sum())


def fmt(N, D, idx, label):
    p, lo, hi, n, d, _ = stat(N, D, idx)
    return '%s %d/%d=%.3f [%.3f,%.3f]' % (label, n, d, p, lo, hi)


def kappa(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


CSV = []   # row, point, truth, label, share, lo, hi, n_objects, n_recordings


def emit(row, tr, label, N, D, idx):
    p, lo, hi, n, d, nr = stat(N, D, idx)
    CSV.append([row, '+0', tr, label, p, lo, hi, d, nr])


from scipy.stats import norm
for row in ROWS:
    keys = sorted((k[1], k[2]) for k in L if k[0] == row)
    recs = sorted({q[0] for q in keys}); n = len(recs)
    idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    lab = {q: L[(row,) + q][0] for q in keys}; note = {q: L[(row,) + q][1] for q in keys}
    miss_t = [q for q in keys if q not in truth]; miss_v = [q for q in keys if v4call(row, q) is None]
    print('\n=== %s: %d objects, %d recordings; missing truth %d, missing v4 call %d' % (row, len(keys), n, len(miss_t), len(miss_v)))
    assert not miss_t and not miss_v
    mv = lambda q: truth[q] == 1; st = lambda q: truth[q] == 0
    print('   truly moved %d, truly stayed %d' % (sum(map(mv, keys)), sum(map(st, keys))))
    lying = lambda q: lab[q] == 'MOVED' and 'lying' in note[q]
    upright = lambda q: lab[q] == 'MOVED' and 'displaced upright' in note[q]
    border_only = lambda q: lab[q] == 'MOVED' and note[q] == 'borderline'
    for trn, cond in (('moved', mv), ('stayed', st)):
        for lb, f in (('MOVED', lambda q: lab[q] == 'MOVED'), ('MOVED_lying', lying), ('MOVED_upright', upright),
                      ('STAYED', lambda q: lab[q] == 'STAYED'), ('GONE_ALTERED', lambda q: lab[q] == 'GONE_ALTERED'),
                      ('UNSURE', lambda q: lab[q] == 'UNSURE')):
            emit(row, trn, lb, *share_fn(recs, keys, f, cond), idx)
    S = []
    for c in ('MOVED', 'GONE_ALTERED', 'STAYED', 'UNSURE'):
        S.append(fmt(*share_fn(recs, keys, lambda q, c=c: lab[q] == c, mv), idx, c))
    S.append(fmt(*share_fn(recs, keys, lying, mv), idx, 'lying'))
    S.append(fmt(*share_fn(recs, keys, upright, mv), idx, 'upright'))
    S.append(fmt(*share_fn(recs, keys, border_only, mv), idx, 'A-borderline-only'))
    print('  (a) moved:', '; '.join(S))
    mvs = lambda q: truth[q] == 1 and lab[q] != 'UNSURE'
    emit(row, 'moved', 'moved_share_excl_unsure', *share_fn(recs, keys, lambda q: lab[q] == 'MOVED', mvs), idx)
    print('  (a) moved, UNSURE out:', '; '.join(fmt(*share_fn(recs, keys, lambda q, c=c: lab[q] == c, mvs), idx, c)
                                          for c in ('MOVED', 'GONE_ALTERED', 'STAYED')))
    print('  (b) stayed:', '; '.join(fmt(*share_fn(recs, keys, lambda q, c=c: lab[q] == c, st), idx, c)
                                    for c in ('STAYED', 'GONE_ALTERED', 'MOVED', 'UNSURE')),
          '; MOVED-lying', fmt(*share_fn(recs, keys, lying, st), idx, ''))
    # (c) v4 on same objects/clip
    real = lambda q: real_call.get(q)
    call = {q: v4call(row, q) for q in keys}
    kv = [q for q in keys if call[q] is not None]
    if row == 'REAL':
        hit = lambda q: call[q] != 'STAYED'
    else:
        hit = lambda q: call[q] == 'MOVED' or (call[q] == 'GONE_ALTERED' and real(q) == 'GONE_ALTERED')
    fa = lambda q: call[q] != 'STAYED'
    emit(row, 'moved', 'v4_H3', *share_fn(recs, kv, hit, mv), idx)
    emit(row, 'stayed', 'v4_F3', *share_fn(recs, kv, fa, st), idx)
    print('  (c) v4', fmt(*share_fn(recs, kv, hit, mv), idx, 'H3'), ';', fmt(*share_fn(recs, kv, fa, st), idx, 'F3'),
          '; v4 classes', dict(Counter(call[q] for q in kv)))
    ag = [q for q in kv if lab[q] != 'UNSURE']
    a = [lab[q] != 'STAYED' for q in ag]; b = [call[q] != 'STAYED' for q in ag]
    ri = {s: i for i, s in enumerate(recs)}
    bk = []
    A_ = np.array(a); B_ = np.array(b); R_ = np.array([ri[q[0]] for q in ag])
    byrec = [np.where(R_ == i)[0] for i in range(n)]
    for j in range(2000):   # kappa interval: 2,000 recording resamples from the first rows of the same index matrix
        sel = np.concatenate([byrec[i] for i in idx[j]])
        bk.append(kappa(A_[sel], B_[sel]))
    agree = lambda q: (lab[q] != 'STAYED') == (call[q] != 'STAYED')
    print('  (c) binary blind vs v4 (UNSURE out):', fmt(*share_fn(recs, ag, agree, lambda q: True), idx, 'agreement'),
          'kappa %.3f [%.3f,%.3f]' % ((kappa(a, b),) + ci(np.array(bk))),
          'blind-not/v4-stayed %d, blind-stayed/v4-not %d' % (sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))))
    hits = lambda q: mv(q) and hit(q)
    emit(row, 'moved', 'share_of_v4_hits_seen_moved', *share_fn(recs, kv, lambda q: lab[q] == 'MOVED', hits), idx)
    print('  (c) of v4 hits on truly moved:', '; '.join(fmt(*share_fn(recs, kv, f, hits), idx, nm) for nm, f in
          (('MOVED', lambda q: lab[q] == 'MOVED'), ('lying', lying), ('GONE', lambda q: lab[q] == 'GONE_ALTERED'),
           ('STAYED', lambda q: lab[q] == 'STAYED'), ('UNSURE', lambda q: lab[q] == 'UNSURE'))))
    # (d) blind d' (UNSURE kept in denominators)
    Nh, Dm = share_fn(recs, keys, lambda q: lab[q] == 'MOVED', mv); Nf, Ds = share_fn(recs, keys, lambda q: lab[q] == 'MOVED', st)
    dp = lambda nh, dm, nf, ds: norm.ppf((nh + .5) / (dm + 1)) - norm.ppf((nf + .5) / (ds + 1))
    d0 = dp(Nh.sum(), Dm.sum(), Nf.sum(), Ds.sum())
    dbs = dp(Nh[idx].sum(1), Dm[idx].sum(1), Nf[idx].sum(1), Ds[idx].sum(1))
    CSV.append([row, '+0', 'all', 'blind_dprime', d0, *ci(dbs), len(keys), n])
    print("  (d) blind d' %.2f [%.2f,%.2f]" % ((d0,) + ci(dbs)))
    # (e) pass 2
    ly = np.array([int(p2[(row, s)]) if (row, s) in p2 else np.nan for s in recs], float)
    kset = set(keys)
    tf = np.array([sum(fell[q] for q in fr if q[0] == s and q in kset) for s in recs], float)
    tf_all = np.array([sum(fell[q] for q in fr if q[0] == s) for s in recs], float)
    assert (tf == tf_all).all(), 'fallen pins outside the audited set'
    ok = np.isfinite(ly)
    dif = ly - tf; md = np.nanmean(dif)
    mbs = np.nanmean(dif[idx], 1)
    def corr(x, y):
        return np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan
    with np.errstate(invalid='ignore', divide='ignore'):
        cbs = np.array([corr(ly[i], tf[i]) for i in idx[:B]])
    CSV.append([row, '+0', 'fell', 'lying_count', float(np.nansum(ly)), '', '', int(ok.sum()), n])
    CSV.append([row, '+0', 'fell', 'truly_fallen_count', float(tf.sum()), '', '', int(ok.sum()), n])
    print('  (e) clips %d with pass2; lying counted %d vs truly fallen %d; mean diff %.2f [%.2f,%.2f]; r %s [%.3f,%.3f]' % (
        ok.sum(), np.nansum(ly), tf.sum(), md, *ci(mbs), ('%.3f' % corr(ly, tf)) if np.isfinite(corr(ly, tf)) else 'undefined (no variation)', *ci(cbs)))
    # (f)
    if row == 'T0_SYS':
        sm = lambda q: state[q][0] == 1; ss = lambda q: state[q][0] == 0
        print('  (f) state sample0: moved %d stayed %d; state vs truth agreement %d/%d' % (
            sum(map(sm, keys)), sum(map(ss, keys)), sum(state[q][0] == truth[q] for q in keys), len(keys)))
        for nm, cond in (('state-moved', sm), ('state-stayed', ss), ('state-moved&truly-stayed', lambda q: sm(q) and st(q)),
                         ('state-moved&truly-moved', lambda q: sm(q) and mv(q)), ('state-stayed&truly-moved', lambda q: ss(q) and mv(q)),
                         ('state-stayed&truly-stayed', lambda q: ss(q) and st(q)), ('state-fell', lambda q: state[q][1] == 1)):
            print('    %s:' % nm, '; '.join(fmt(*share_fn(recs, keys, lambda q, c=c: lab[q] == c, cond), idx, c)
                                         for c in ('MOVED', 'GONE_ALTERED', 'STAYED', 'UNSURE')),
                  '; lying', fmt(*share_fn(recs, keys, lying, cond), idx, ''))
        print('    v4 not-STAYED given state-moved', fmt(*share_fn(recs, keys, lambda q: call[q] != 'STAYED', sm), idx, ''),
              '; given state-stayed', fmt(*share_fn(recs, keys, lambda q: call[q] != 'STAYED', ss), idx, ''))
    if row == 'REAL':
        for c in ('STAYED', 'UNSURE', 'GONE_ALTERED'):
            print('   REAL truly-moved labelled %s notes:' % c, dict(Counter(note[q] for q in keys if mv(q) and lab[q] == c)))
        print('   REAL truly-stayed labelled MOVED/UNSURE notes:', dict(Counter((lab[q], note[q]) for q in keys if st(q) and lab[q] != 'STAYED')))
        print('   REAL v4 real class on truly-moved labelled UNSURE:', dict(Counter(call[q] for q in keys if mv(q) and lab[q] == 'UNSURE')))

# ---- table
def f4(x):
    return '' if x == '' or (isinstance(x, float) and not np.isfinite(x)) else ('%.4f' % x if isinstance(x, float) else str(x))


head = ['# Blind audit shares (verifier V20; design decision.md C45; join accepted in C49). Script: code/v20_audit_join.py.',
        '# Label files: labels_partA_blind.csv sha256 %s; labels_partB_blind.csv sha256 %s (probes/final_audit, hashes checked against HASHES.txt).'
        % (want['labels_partA_blind.csv'], want['labels_partB_blind.csv']),
        '# 23 fold-0 development recordings (COGVX5BI2V: 11), point +0, one clip per recording and row (seed 0 / sample 0).',
        '# Labellers: A = REAL, BASE, T0_SYS; B = P1, VACE14B, COGVX5BI2V. Truth: T2/scores/pins_p0.json FROZEN (moved = >2 cm or tilt >45 deg).',
        '# share = labelled share among objects of the truth class (UNSURE kept in the denominator unless the label says excl_unsure);',
        '# lo/hi = recording bootstrap 95 % interval (10,000, default_rng(0) per row). MOVED_lying / MOVED_upright are parts of MOVED',
        '# (labeller A\'s plain "borderline" MOVED notes are in neither). Per-row lines: moved_share_excl_unsure; v4_H3 / v4_F3 = read-out v4',
        '# (C26a i) on the same objects and clip; share_of_v4_hits_seen_moved (n_objects = v4 hits); blind_dprime (labeller MOVED only,',
        '# +0.5 correction; truth=all); lying_count / truly_fallen_count (second pass, sums over clips; n_objects = clips).']
with open(OUT, 'x', newline='') as fh:
    fh.write('\n'.join(head) + '\n')
    w = csv.writer(fh)
    w.writerow(['row', 'point', 'truth', 'label', 'share', 'lo', 'hi', 'n_objects', 'n_recordings'])
    for r in CSV:
        w.writerow([f4(x) for x in r])
print('wrote', OUT, len(CSV), 'data lines')
