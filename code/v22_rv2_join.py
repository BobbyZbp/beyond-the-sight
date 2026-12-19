"""V22 (verifier): join the blind labels of the RV2 appearance-repair audit (PA4 parts A and B; decision.md C40 (c), C40b, C54)
with the truth (T2/scores/pins_p0.json FROZEN) and the read-out v4 calls (T3r4/rv2_s0X_calls.json point 0; T0_GT: T3r4/T0_GT_p0.json
per_sample index 0). Rows: T0_GT (= index name T0_norepair; labeller A), RV2_s03 (A), RV2_s01, RV2_s02 (B). Point +0, 23 recordings.
Recording bootstrap 10,000, numpy default_rng(0) per row (same index matrix for every row, since the 23 recordings are the same,
so row differences are paired). Prints the V22 numbers and writes tables/rv2_audit_shares.csv (new file; refuses to overwrite).
Loading follows code/v20_audit_join.py; counting is written here.
    OMP_NUM_THREADS=2 PYTHONPATH= $B/env/rfr/bin/python code/v22_rv2_join.py
"""
import csv, json, os, sys, hashlib
import numpy as np
from collections import Counter

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RA = OO + '/probes/rv2_audit/'
OUT = OO + '/tables/rv2_audit_shares.csv'
B = 10000
if os.path.exists(OUT):
    sys.exit('refusing to overwrite ' + OUT)

# ---- hashes (two line formats: "hash file time ..." and "partX file sha256 hash utc ...")
want = {}
for l in open(RA + 'HASHES.txt'):
    p = l.split()
    if len(p) >= 4 and p[2] == 'sha256':
        want[p[1]] = p[3]
    elif len(p) >= 2 and len(p[0]) == 64:
        want[p[1]] = p[0]
FILES = ['labels_rv2_partA_blind.csv', 'labels_rv2_partB_blind.csv', 'pass2_rv2_partA_blind.csv', 'pass2_rv2_partB_blind.csv']
assert set(FILES) <= set(want), want
for f in FILES:
    got = hashlib.sha256(open(RA + f, 'rb').read()).hexdigest()
    print('HASH', f, 'OK' if got == want[f] else 'MISMATCH ' + got)
    assert got == want[f]

rd = lambda f: list(csv.DictReader(open(RA + f)))
REN = {'T0_norepair': 'T0_GT'}
labA = {r['sheet']: r for r in rd('labels_rv2_partA_blind.csv')}
labB = {r['sheet']: r for r in rd('labels_rv2_partB_blind.csv')}
idxA = rd('partA/index_partA.csv'); idxB = rd('partB/index_partB.csv')
assert set(labA) == {r['sheet'] for r in idxA} and len(labA) == len(idxA) == 388
assert set(labB) == {r['sheet'] for r in idxB} and len(labB) == len(idxB) == 388
L = {}
for idx, lab in ((idxA, labA), (idxB, labB)):
    for r in idx:
        k = (REN.get(r['row'], r['row']), r['scene'], int(r['object']))
        assert k not in L
        L[k] = (lab[r['sheet']]['label'], lab[r['sheet']]['note'])
ROWS = ['T0_GT', 'RV2_s01', 'RV2_s02', 'RV2_s03']
LABELLER = {'T0_GT': 'A', 'RV2_s03': 'A', 'RV2_s01': 'B', 'RV2_s02': 'B'}
KEYS = {row: sorted((k[1], k[2]) for k in L if k[0] == row) for row in ROWS}
assert all(KEYS[r] == KEYS['T0_GT'] for r in ROWS), 'rows do not cover the same objects'
keys = KEYS['T0_GT']; recs = sorted({q[0] for q in keys}); n = len(recs)
print('objects', len(keys), 'recordings', n)
for row in ROWS:
    print('CLASSES', row, LABELLER[row], dict(Counter(L[(row,) + q][0] for q in keys)))

# ---- truth
P = json.load(open(OO + '/T2/scores/pins_p0.json'))['pins']
fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
truth = {q: int(o['outcome']) for q, o in fr.items()}; fell = {q: int(o['fell']) for q, o in fr.items()}
assert all(q in truth for q in keys)
mv = lambda q: truth[q] == 1; st = lambda q: truth[q] == 0
print('truly moved %d, truly stayed %d' % (sum(map(mv, keys)), sum(map(st, keys))))

# ---- v4 calls (point 0)
call = {}; realc = {}
for row in ROWS[1:]:
    c = json.load(open(OO + '/T3r4/rv2_s0%s_calls.json' % row[-1]))['calls']
    d = {}
    for x in c:
        if int(x['point']) != 0:
            continue
        q = (x['recording'], int(x['object']))
        assert int(x['truth']) == truth[q]
        d[q] = x[row + '_v4']
        assert realc.get(q, x['REAL_v4']) == x['REAL_v4']; realc[q] = x['REAL_v4']
    call[row] = d
t0 = json.load(open(OO + '/T3r4/T0_GT_p0.json')); assert t0['seeds'][0] == '0'
call['T0_GT'] = {q: t0['per_sample']['%s|%d' % q][0] for q in keys}
for x, v in t0['real'].items():
    q = (x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1]))
    if q in realc:
        assert realc[q] == v
for row in ROWS:
    assert all(q in call[row] for q in keys), row

# ---- pass 2
p2 = {}
for part, ci_f, p_f in (('A', 'partA/clip_index_partA.csv', 'pass2_rv2_partA_blind.csv'),
                        ('B', 'partB/clip_index_partB.csv', 'pass2_rv2_partB_blind.csv')):
    cix = {r['clip']: r for r in rd(ci_f)}
    for r in rd(p_f):
        c = cix[r['clip']]; k = (REN.get(c['row'], c['row']), c['scene'])
        assert k not in p2
        p2[k] = (int(r['lying_pins']), r['frame'])

idx = np.random.default_rng(0).integers(0, n, size=(B, n))
ri = {s: i for i, s in enumerate(recs)}


def ci(v):
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def ND(num, den):
    N = np.zeros(n); D = np.zeros(n)
    for q in keys:
        if den(q):
            D[ri[q[0]]] += 1; N[ri[q[0]]] += bool(num(q))
    return N, D


def stat(N, D):
    with np.errstate(invalid='ignore', divide='ignore'):
        bs = N[idx].sum(1) / D[idx].sum(1)
    return N.sum() / D.sum(), bs


lab = {row: {q: L[(row,) + q][0] for q in keys} for row in ROWS}
note = {row: {q: L[(row,) + q][1] for q in keys} for row in ROWS}
CLS = {
    'MOVED': lambda r, q: lab[r][q] == 'MOVED',
    'MOVED_lying': lambda r, q: lab[r][q] == 'MOVED' and 'lying' in note[r][q],
    'MOVED_upright': lambda r, q: lab[r][q] == 'MOVED' and 'displaced upright' in note[r][q],
    'STAYED': lambda r, q: lab[r][q] == 'STAYED',
    'GONE_ALTERED': lambda r, q: lab[r][q] == 'GONE_ALTERED',
    'UNSURE': lambda r, q: lab[r][q] == 'UNSURE'}
CSV = []; R = {}


def emit(row, tr, label, N, D, extra=None):
    p, bs = stat(N, D); lo, hi = ci(bs)
    CSV.append([row, '+0', tr, label, p, lo, hi, int(D.sum()), int((D > 0).sum())])
    R[(row, tr, label)] = (p, lo, hi, int(N.sum()), int(D.sum()), bs)
    return p


for row in ROWS:
    for trn, cond in (('moved', mv), ('stayed', st)):
        for lb, f in CLS.items():
            emit(row, trn, lb, *ND(lambda q, f=f: f(row, q), cond))
    emit(row, 'moved', 'moved_share_excl_unsure', *ND(lambda q: lab[row][q] == 'MOVED', lambda q: mv(q) and lab[row][q] != 'UNSURE'))
    emit(row, 'all', 'GONE_ALTERED', *ND(lambda q: lab[row][q] == 'GONE_ALTERED', lambda q: True))
    c = call[row]
    hit = lambda q: c[q] == 'MOVED' or (c[q] == 'GONE_ALTERED' and realc[q] == 'GONE_ALTERED')
    emit(row, 'moved', 'v4_H3', *ND(hit, mv))
    emit(row, 'stayed', 'v4_F3', *ND(lambda q: c[q] != 'STAYED', st))
    emit(row, 'moved', 'share_of_v4_hits_seen_moved', *ND(lambda q: lab[row][q] == 'MOVED', lambda q: mv(q) and hit(q)))
    # pass 2
    ly = np.array([p2[(row, s)][0] for s in recs], float)
    tf = np.array([sum(fell[q] for q in fr if q[0] == s) for s in recs], float)
    tfk = np.array([sum(fell[q] for q in keys if q[0] == s) for s in recs], float)
    assert (tf == tfk).all(), 'fallen pins outside the audited set'
    r_ = np.corrcoef(ly, tf)[0, 1] if ly.std() > 0 else np.nan
    md = (ly - tf).mean(); mlo, mhi = ci((ly - tf)[idx].mean(1))
    CSV.append([row, '+0', 'fell', 'lying_count', float(ly.sum()), '', '', n, n])
    CSV.append([row, '+0', 'fell', 'truly_fallen_count', float(tf.sum()), '', '', n, n])
    fc = Counter(p2[(row, s)][1] for s in recs)
    for fcl in ('plausible photo', 'minor artefacts', 'broken', 'computer render'):
        CSV.append([row, '+0', 'clip', 'frame_' + fcl.replace(' ', '_'), float(fc.get(fcl, 0)), '', '', n, n])
    assert sum(fc.values()) == n and set(fc) <= {'plausible photo', 'minor artefacts', 'broken', 'computer render'}, fc
    g = lambda t, l: '%.3f [%.3f,%.3f] (%d/%d)' % R[(row, t, l)][:5]
    print('\n=== %s (labeller %s)' % (row, LABELLER[row]))
    print('  stayed: STAYED %s; GONE_ALTERED %s; MOVED %s; UNSURE %s' % tuple(g('stayed', l) for l in ('STAYED', 'GONE_ALTERED', 'MOVED', 'UNSURE')))
    print('  moved : MOVED %s (lying %s, upright %s); GONE_ALTERED %s; STAYED %s; UNSURE %s' % tuple(
        g('moved', l) for l in ('MOVED', 'MOVED_lying', 'MOVED_upright', 'GONE_ALTERED', 'STAYED', 'UNSURE')))
    print('  moved excl UNSURE: MOVED %s; all objects GONE_ALTERED %s' % (g('moved', 'moved_share_excl_unsure'), g('all', 'GONE_ALTERED')))
    print('  v4 H3 %s; F3 %s; of v4 hits seen MOVED %s' % (g('moved', 'v4_H3'), g('stayed', 'v4_F3'), g('moved', 'share_of_v4_hits_seen_moved')))
    print('  pass2: lying %d vs truly fallen %d; mean diff/clip %.2f [%.2f,%.2f]; r %.3f; frames %s' % (ly.sum(), tf.sum(), md, mlo, mhi, r_, dict(fc)))

# ---- rule (1) blind half, rule (2)
print('\n=== rule C40 (c) (1) blind half: GONE_ALTERED on truly stayed <= .05 (point estimate decides)')
v4_pass = {'RV2_s01': True, 'RV2_s02': True, 'RV2_s03': True}   # read-out half, both points: tables/rv2_probe.csv, C54
passing = []
for row in ('RV2_s01', 'RV2_s02', 'RV2_s03'):
    p, lo, hi, a, b, _ = R[(row, 'stayed', 'GONE_ALTERED')]
    ok = p <= .05
    print('  %s: %.3f [%.3f,%.3f] (%d/%d) -> %s; read-out half PASS; both halves %s' % (row, p, lo, hi, a, b, 'MET' if ok else 'NOT MET',
                                                                                         'PASS' if ok and v4_pass[row] else 'FAIL'))
    if ok and v4_pass[row]:
        passing.append(row)
chosen = passing[-1] if passing else None
print('rule (2): chosen strength', chosen, '-> probe verdict', 'GO' if chosen else 'NO-GO')


# ---- C54 against T0_GT (paired by recording)
def diff(row, tr, l):
    a = R[(row, tr, l)]; b = R[('T0_GT', tr, l)]
    d = a[0] - b[0]; lo, hi = ci(a[5] - b[5])
    return d, lo, hi


print('\n=== C54 vs T0_GT (same 194 objects; T0_GT labelled by A)')
fp = {row: sum(1 for s in recs if p2[(row, s)][1] == 'plausible photo') for row in ROWS}
for row in ('RV2_s03', 'RV2_s01', 'RV2_s02'):
    dm = diff(row, 'moved', 'MOVED'); dg = diff(row, 'moved', 'GONE_ALTERED')
    dmx = diff(row, 'moved', 'moved_share_excl_unsure')
    i_ = R[(row, 'stayed', 'GONE_ALTERED')][0] <= .05
    ii = dm[0] >= -.05 and dg[0] <= .05
    iii = fp[row] > fp['T0_GT']
    print('  %s%s: (i) %s; (ii) dMOVED %+.3f [%+.3f,%+.3f], dGONE %+.3f [%+.3f,%+.3f] -> %s (dMOVED excl UNSURE %+.3f [%+.3f,%+.3f]); '
          '(iii) plausible %d vs %d -> %s' % (row, '' if LABELLER[row] == 'A' else ' [CROSS-LABELLER]', 'MET' if i_ else 'NOT MET',
                                             *dm, *dg, 'MET' if ii else 'NOT MET', *dmx, fp[row], fp['T0_GT'], 'MET' if iii else 'NOT MET'))
# labeller handle: same-labeller and cross-labeller contrasts between rows with near-identical v4 calls
same_calls = sum(call['RV2_s02'][q] == call['RV2_s03'][q] for q in keys)
print('  v4 calls RV2_s02 == RV2_s03 on %d/%d objects (B vs A on near-same pictures):' % (same_calls, len(keys)))
for l in ('MOVED', 'GONE_ALTERED', 'UNSURE'):
    a = R[('RV2_s02', 'moved', l)]; b = R[('RV2_s03', 'moved', l)]
    print('    moved %s: s02(B) %.3f vs s03(A) %.3f, diff %+.3f [%+.3f,%+.3f]' % (l, a[0], b[0], a[0] - b[0], *ci(a[5] - b[5])))
agree = lambda r1, r2: sum(lab[r1][q] == lab[r2][q] for q in keys)
print('    per-object label agreement: s01-s02 (B,B) %d, s03-T0 (A,A) %d, s02-s03 (B,A) %d, s01-T0 (B,A) %d of %d' % (
    agree('RV2_s01', 'RV2_s02'), agree('RV2_s03', 'T0_GT'), agree('RV2_s02', 'RV2_s03'), agree('RV2_s01', 'T0_GT'), len(keys)))
for r1, r2 in (('RV2_s01', 'T0_GT'), ('RV2_s02', 'RV2_s03'), ('RV2_s03', 'T0_GT'), ('RV2_s01', 'RV2_s02')):
    print('    cross-tab (%s label, %s label) where they differ, by truth:' % (r1, r2),
          dict(Counter(('moved' if mv(q) else 'stayed', lab[r1][q], lab[r2][q]) for q in keys if lab[r1][q] != lab[r2][q])))


# ---- table
def f4(x):
    return '' if x == '' or (isinstance(x, float) and not np.isfinite(x)) else ('%.4f' % x if isinstance(x, float) else str(x))


head = ['# Blind audit of the appearance-repair renderer RV2 (verifier V22; rules decision.md C40 (c), C40b, C54). Script: code/v22_rv2_join.py.',
        '# Label files (probes/rv2_audit, sha256 checked against HASHES.txt): labels_rv2_partA_blind.csv %s; labels_rv2_partB_blind.csv %s;'
        % (want['labels_rv2_partA_blind.csv'], want['labels_rv2_partB_blind.csv']),
        '# pass2_rv2_partA_blind.csv %s; pass2_rv2_partB_blind.csv %s.' % (want['pass2_rv2_partA_blind.csv'], want['pass2_rv2_partB_blind.csv']),
        '# 23 fold-0 development recordings, point +0, ground-truth states, one clip per recording and row; 194 objects (78 truly moved / 116 stayed).',
        '# Labellers: A = T0_GT (scene-memory render without repair; index name T0_norepair) and RV2_s03; B = RV2_s01, RV2_s02. Truth: T2/scores/pins_p0.json FROZEN.',
        '# share = labelled share among objects of the truth class (UNSURE kept in the denominator unless the label says excl_unsure); truth=all: all 194 objects.',
        '# lo/hi = recording bootstrap 95 % interval (10,000, default_rng(0); one index matrix for all rows). MOVED_lying / MOVED_upright are parts of MOVED.',
        '# v4_H3 / v4_F3 = read-out v4 (C26a i) on the same objects (T3r4/rv2_s0X_calls.json point 0; T0_GT: T3r4/T0_GT_p0.json sample 0).',
        '# lying_count / truly_fallen_count and frame_<class> (second pass, sums / clip counts over 23 clips; n_objects = clips).']
with open(OUT, 'x', newline='') as fh:
    fh.write('\n'.join(head) + '\n')
    w = csv.writer(fh)
    w.writerow(['row', 'point', 'truth', 'label', 'share', 'lo', 'hi', 'n_objects', 'n_recordings'])
    for r in CSV:
        w.writerow([f4(x) for x in r])
print('wrote', OUT, len(CSV), 'data lines')
