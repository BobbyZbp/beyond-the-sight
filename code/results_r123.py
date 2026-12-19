"""Card S4 (role scorer): the project's three results R1, R2, R3, the ablation table and the plain-words page, on the 126
development recordings (never TEST), from existing per-object files and the frozen read-out v4 (code/readout4.py, sha256 checked).
Definitions: decision.md C48 (method = A0 + current gate + SYS-M sampler + scene-memory render; R1 on future 1; R2 coverage@K with ONE
match definition at matched K; R3), C26a (i) (three-class scoring, d-prime +0.5), C44 / C49 (verified rows), C50 (rule gate =
existing row RULEGATE), C45 / C49 (blind audit: numbers placed from tables/blind_audit_shares.csv, joined by the verifier).
Reuses by import: score_video4.score (C26a (i) scorer, the one that built tables/video_rows_r4.csv; only its file loader is
replaced so a row can take selected samples or merge seed files), sys_belief_m.run_point / metrics / table (state-level SYS-M,
SYSMW, NAIVE), s3_read4.samples (clip paths), readout4.read4, the harness outcome rule (state vectors of stored samples).
Match (C48 R2): a future matches iff its binary moved vector equals the truth on EVERY scored object of the recording (the 1,007
set; truth = pins_p{k}.json FROZEN outcome: > 2 cm or tilt > 45 deg). State rows: vector of the sampled state (harness rule);
video / picture rows: read-out v4 class != STAYED (GONE_ALTERED counts as moved). coverage@K = share of recordings in which one of
the FIRST K futures matches (prefixes of the stored futures, the same futures that were rendered).
Sub-commands (one process, OMP 2):
  read      read the clips / pictures that are not yet read with v4 into T3r4_s4/<NAME>_p<k>.json (new files; s3_read4 format);
            rows: BASE seed 3, CV750_{SYS,NAIVE,GT}, P1-P3 seed 1, VACE14B +2, SYS-M futures 2-4 pictures (sys/t0/SYSM, when they
            exist), +8 pictures of the method / naive sample 0, LTXV / COSMOS2B (when clips exist). [--only NAME,..] [--refresh]
  golden    golden checks only (nothing written)
  r1 | r2 | r3 | ablations | plain     (each runs the golden checks first; r3 / ablations / plain need r1 + r2 outputs)
  all       golden, r1, r2, r3, ablations, plain
    OMP_NUM_THREADS=2 PYTHONPATH= $B/env/rfr/bin/python code/results_r123.py all
Outputs: tables/R1_which_objects_fall.csv, R2_coverage.csv, R3_looks_real_stays_honest.csv, ablations.csv, R123_plain.md,
tables/R123_golden.txt; one line per run in logs/method_variants.jsonl. EXPLORATORY (dev); no verdict words are written here.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '2'
import csv
import hashlib
import json
import sys
import time

import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
sys.path.insert(0, OO + '/code')
import score_video4 as S4  # noqa: E402

ORIG_LOAD = S4.load
SHA = '5e8782b545cff02aeea0dee3c914eb3073b7eff3e8a53b5b8dfe44e66abbc6ac'
# T8 (decision.md C65, card T8 D): BTS_RESULTS_ROOT=<data root> reads every development INPUT from that root (the post-fix layout
# written by code/devfix_assemble.py: $OO/devfix/oo, run with BTS_DEV_RUNS=<fixed inputs root>) and writes the tables to
# <root>/tables (-> $OO/tables/postfix). Unset (default): $OO, the pre-fix behaviour, unchanged. In post-fix mode the golden checks
# that compare with PRE-FIX stored numbers are skipped (listed as 'skip'); the structural ones run; `read` and `rulegate_a0` refuse.
DATA = os.environ.get('BTS_RESULTS_ROOT', OO)
POSTFIX = DATA != OO
# T10 (decision.md C65c RULING 1): input tables (the audit csvs devfix_assemble links) are read from TIN = DATA/tables; in post-fix mode
# every table is WRITTEN to BTS_TABLES_OUT (required: a real folder, $OO/tables/postfix), never into a folder holding links to pre-fix
# tables, and every writer opens through wopen(), which refuses a path resolving into $OO/tables outside postfix/ or outside DATA/T.
TIN = DATA + '/tables'
T = TIN
if POSTFIX:
    T = os.environ.get('BTS_TABLES_OUT', '')
    if not T or os.path.islink(T.rstrip('/')) or not os.path.isdir(T):
        sys.exit('post-fix mode: BTS_TABLES_OUT must name an existing real folder (not a link), e.g. $OO/tables/postfix; got %r' % T)
    T = os.path.realpath(T)


def wopen(path, mode='w', **kw):
    """T10: the one guard for every writer (post-fix mode); pre-fix mode unchanged"""
    if POSTFIX and path != os.devnull:
        rp, tb = os.path.realpath(path), os.path.realpath(OO + '/tables')
        inside = lambda r, d: r == d or r.startswith(d.rstrip('/') + '/')
        if inside(rp, tb) and not inside(rp, os.path.realpath(tb + '/postfix')):
            sys.exit('refused (post-fix mode): %s resolves to %s, a PRE-FIX table under %s' % (path, rp, tb))
        if not (inside(rp, T) or inside(rp, os.path.realpath(DATA))):
            sys.exit('refused (post-fix mode): %s resolves to %s, outside %s and %s' % (path, rp, T, DATA))
    return open(path, mode, **kw)


OUTD = DATA + '/T3r4_s4'
VLOG = DATA + '/logs/method_variants.jsonl'
F_R1, F_R2, F_R3 = T + '/R1_which_objects_fall.csv', T + '/R2_coverage.csv', T + '/R3_looks_real_stays_honest.csv'
F_AB, F_PL, F_GO = T + '/ablations.csv', T + '/R123_plain.md', T + '/R123_golden.txt'
F_AUD = TIN + '/blind_audit_shares.csv'
NBOOT = 10000
POINTS = (0, 2)

# ------------------------------------------------------------------------------------------------ row registry (video / picture rows)
def t3(n):
    return DATA + '/T3r4/%s_p{k}.json' % n


def t4(n):
    return OUTD + '/%s_p{k}.json' % n


# name -> list of parts; part = list of alternatives (path with {k}, sample slice or None = all samples of the file)
SRC = {
    'METHOD': [[(t3('T0_SYS'), (0, 1)), (t4('T0_SYS_S0'), None)]],
    'NAIVE': [[(t3('T0_NAIVE'), (0, 1)), (t4('T0_NAIVE_S0'), None)]],
    'NAIVE_K4': [[(t3('T0_NAIVE'), (0, 4))]],
    'METHOD_K4': [[(t3('T0_SYS'), (0, 1))], [(t4('SYSM_F'), None)]],
    'T0_SYS_012': [[(t3('T0_SYS'), (0, 3))]], 'T0_NAIVE_012': [[(t3('T0_NAIVE'), (0, 3))]],
    'T0_GT': [[(t3('T0_GT'), None)]],
    'BASE': [[(t3('BASE'), None)]], 'BASE_K4': [[(t3('BASE'), None)], [(t4('BASE_S3'), None)]],
    'LORA_D': [[(t3('LORA_D'), None)]], 'FROZEN_VIDEO': [[(t3('FROZEN_VIDEO'), None)]],
    'P1': [[(t3('P1'), None)]], 'P2': [[(t3('P2'), None)]], 'P3': [[(t3('P3'), None)]],
    'P1_K2': [[(t3('P1'), None)], [(t4('P1_S1'), None)]], 'P2_K2': [[(t3('P2'), None)], [(t4('P2_S1'), None)]],
    'P3_K2': [[(t3('P3'), None)], [(t4('P3_S1'), None)]],
    'VACE14B': [[(t3('VACE14B'), None), (t4('VACE14B'), None)]],
    'COGVX5BI2V': [[(t3('COGVX5BI2V'), None)]], 'WANI2V14B': [[(t3('WANI2V14B'), None)]],
    'LTXV': [[(t4('LTXV_P2B'), None), (t4('LTXV'), None)]],
    'LTXV4': [[(t4('LTXV_P2B'), None), (t4('LTXV'), None)], [(t4('LTXV_S23'), None)]], 'COSMOS2B': [[(t4('COSMOS2B'), None)]],
    'BASE_S0': [[(t3('BASE'), (0, 1))]], 'LTXV_S0': [[(t4('LTXV_P2B'), (0, 1)), (t4('LTXV'), (0, 1))]],
    'VACE14B_S0': [[(t3('VACE14B'), (0, 1)), (t4('VACE14B'), (0, 1))]],
    'CV750_SYS': [[(t4('CV750_SYS'), None)]], 'CV750_NAIVE': [[(t4('CV750_NAIVE'), None)]], 'CV750_GT': [[(t4('CV750_GT'), None)]],
}
PLAIN = {'METHOD': 'our method (future 1, scene-memory picture)', 'REAL': 'real return frame (read-out ceiling)',
         'FROZEN_VIDEO': 'frozen memory (video)', 'BASE': 'base video model (VACE-1.3B)', 'BASE_K4': 'base video model (4 seeds)',
         'LORA_D': 'video LoRA without state', 'P1': 'prompt-pushed P1', 'P2': 'prompt-pushed P2', 'P3': 'prompt-pushed P3',
         'P1_K2': 'prompt-pushed P1 (2 seeds)', 'P2_K2': 'prompt-pushed P2 (2 seeds)', 'P3_K2': 'prompt-pushed P3 (2 seeds)',
         'NAIVE': 'naive physics (sample 0, same renderer)', 'NAIVE_K4': 'naive physics (4 samples, same renderer)',
         'VACE14B': 'VACE-14B', 'COGVX5BI2V': 'CogVideoX-5B-I2V', 'WANI2V14B': 'Wan2.1-I2V-14B', 'LTXV': 'LTX-Video',
         'COSMOS2B': 'Cosmos-Predict2-2B', 'T0_GT': 'scene-memory render of true states', 'METHOD_K4': 'our method (4 futures, pictures)',
         'CV750_SYS': 'render-LoRA of our future 1 (no scene memory)', 'CV750_NAIVE': 'render-LoRA of naive sample 0',
         'CV750_GT': 'render-LoRA of true states', 'METHOD_STATE': 'our method (future 1, state level)',
         'SYS-M': 'our method (state level)', 'SYSMW': 'without the gate (top-4 physics, state level)',
         'NAIVE_STATE': 'naive physics (state level)', 'SYS': 'old sampler SYS (state level)',
         'RULEGATE': 'rule gate on the corrected-pin filter (fixed threshold; movement test from Twin-in-the-Loop), state level, no picture yet',
         'RULEGATE_K3': 'rule gate on the corrected-pin filter, samples 0-2 as recorded (C17), state level',
         'RULEGATE_A0': 'rule gate (fixed threshold, same filter as ours; movement test from Twin-in-the-Loop), state level, no picture yet',
         'LTXV4': 'LTX-Video (4 seeds)'}
AUDIT_NAME = {'T0_SYS': 'METHOD', 'REAL': 'REAL', 'BASE': 'BASE', 'P1': 'P1', 'VACE14B': 'VACE14B', 'COGVX5BI2V': 'COGVX5BI2V'}

_J = {}


def jload(f):
    if f not in _J:
        _J[f] = json.load(open(f))
    return _J[f]


def gather(name, k):
    parts = []
    for alts in SRC[name]:
        got = None
        for p, sl in alts:
            f = p.replace('{k}', str(k))
            if os.path.exists(f):
                got = (f, sl); break
        if got is None:
            return None
        parts.append(got)
    return parts


def load_row(name, k):
    """-> (gen {(scene, obj): [classes]}, real {(scene, obj): class}, K, [(file, slice)]) or None"""
    parts = gather(name, k)
    if parts is None:
        return None
    gen, real, K, keep = {}, {}, 0, None
    for f, sl in parts:
        d = jload(f)
        assert d.get('readout') == 'v4', f
        n = (sl[1] - sl[0]) if sl else max(1, len(d.get('seeds') or ['']))
        K += n
        cur = {}
        for x, v in d['per_sample'].items():
            q = (x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1]))
            v2 = v[sl[0]:sl[1]] if sl else v
            if len(v2) == n:
                cur[q] = list(v2)
        keep = set(cur) if keep is None else keep & set(cur)
        for q, v in cur.items():
            gen.setdefault(q, []).extend(v)
        for x, c in d['real'].items():
            q = (x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1]))
            assert real.get(q, c) == c, ('real class differs between files', name, q)
            real[q] = c
    gen = {q: v for q, v in gen.items() if q in keep}
    return gen, real, K, parts


def my_load(rowspec, k):
    name, key, K = rowspec
    r = load_row(key, k)
    if r is None:
        print('note: row %s +%d pending (files missing)' % (name, k)); return None
    gen, real, K2, _ = r
    return {q: v for q, v in gen.items() if len(v) >= K}, real


def score_rows(names, ref, k):
    """S4.score (C26a (i)) on rows of the registry; returns {row: dict of HEAD columns} for subset 'all' (+ keys)."""
    S4.load = my_load
    try:
        rows = []
        for n in names:
            r = load_row(n, k)
            if r is not None:
                rows.append((n, n, r[2]))
        L = S4.score(rows, ref, [k])
    finally:
        S4.load = ORIG_LOAD
    out = {}
    for l in L[1:]:
        c = l.split(',')
        d = dict(zip(S4.HEAD, c))
        if d['subset'] == 'all':
            out[d['row']] = d
    return out


def fnum(x):
    return float(x) if x not in ('', None) else np.nan


def common_keys(names, k):
    """the scored object set of a group as S4.score builds it (truth & real & every row's objects with full K)"""
    P = json.load(open(DATA + '/T2/scores/pins_p%d.json' % k))['pins']
    truth = {(o['scene'], int(o['object'])): int(o['outcome']) for o in P if o['method'] == 'FROZEN'}
    keys, real = set(truth), {}
    for n in names:
        r = load_row(n, k)
        if r is None:
            continue
        gen, rl, K, _ = r
        keys &= {q for q, v in gen.items() if len(v) >= K}
        real.update(rl)
    keys &= set(real)
    return sorted(keys), truth, real


# ------------------------------------------------------------------------------------------------ state level (stored samples)
_ST = {}


def state_ctx(k):
    """sys_belief_m.run_point(k) (SYS, NAIVE, SYS-M, SYSMW draws, ensemble M, sel, y) + metrics, cached"""
    if k not in _ST:
        import sys_belief_m as SM
        if POSTFIX:                     # T8: the state code reads the post-fix layout, and egb the fixed inputs
            import egb as E
            assert E.DEV_RUNS != E.RC, 'post-fix mode needs BTS_DEV_RUNS=<fixed inputs root>'
            SM.OO = DATA
        R = SM.run_point(k)
        recs, V, X = SM.metrics(R)
        _ST[k] = (SM, R, recs, V, X)
    return _ST[k]


def harness_vectors(npz, it):
    """per-object per-sample moved vector of a stored sample file by the harness outcome rule (> 2 cm or tilt > 45 deg)"""
    import egb as E
    H = E.H
    truth = dict(np.load(it['sealed']))
    z = np.load(npz)
    P, Q = np.asarray(z['position']), np.asarray(z['quaternion'])
    out = {}
    for j in range(len(truth['role'])):
        if truth['role'][j] not in (1, 2) or not truth['turn_valid'][j] or not truth['return_valid'][j]:
            continue
        yh, _, _ = H.outcome(truth['turn_position'][j][None], truth['turn_quaternion'][j][None], P[:, j], Q[:, j])
        out[int(truth['object_ids'][j])] = np.asarray(yh).astype(bool)
    return out


_FD = {}


def fell_data(k, keys):
    """second outcome "fell" (tilt > 45 deg, harness tilt as in the moved rule) at state level: {row: {scene: (objs, moved (S, n),
    fell (S, n), true fell (n,), true moved (n,))}} for the method's future 1 file (SYS-M), NAIVE_STATE and RULEGATE"""
    if k in _FD:
        return _FD[k]
    import egb as E
    H = E.H
    its = E.items_for(k)
    by = {}
    for q in keys:
        by.setdefault(q[0], []).append(q[1])
    out = {}
    for row in ('SYS-M', 'NAIVE_STATE', 'RULEGATE', 'RULEGATE_A0'):
        D = {}
        for sc, objs in by.items():
            it = its[sc]; truth = dict(np.load(it['sealed'])); z = np.load(STATE_FILES[row].format(k=k, item=it['item']))
            P, Q = np.asarray(z['position']), np.asarray(z['quaternion'])
            col = {int(o): j for j, o in enumerate(truth['object_ids'])}
            mv, fl, tf, tm = [], [], [], []
            for o in objs:
                j = col[o]
                pt, qt = truth['turn_position'][j], truth['turn_quaternion'][j]
                yh, _, th = H.outcome(pt[None], qt[None], P[:, j], Q[:, j])
                y, _, ty = H.outcome(pt[None], qt[None], truth['return_position'][j][None], truth['return_quaternion'][j][None])
                mv.append(np.asarray(yh).astype(bool)); fl.append(np.asarray(th) > H.TILT_DEG)
                tf.append(bool(np.asarray(ty)[0] > H.TILT_DEG)); tm.append(bool(np.asarray(y)[0]))
            D[sc] = (objs, np.stack(mv, 1), np.stack(fl, 1), np.array(tf), np.array(tm))
        out[row] = D
    _FD[k] = out
    return out


STATE_FILES = {'SYS-M': DATA + '/sys/belief3/SYSM/p{k}/{item}_K4.npz', 'SYSMW': DATA + '/sys/belief3/SYSMW/p{k}/{item}_K4.npz',
               'NAIVE_STATE': DATA + '/sys/naive/p{k}/{item}_K4.npz', 'RULEGATE': DATA + '/sys/belief2/RULEGATE/p{k}/{item}_K4.npz',
               'RULEGATE_A0': DATA + '/sys/belief2/RULEGATE_A0/p{k}/{item}_K4.npz'}


def state_rows(k, keys):
    """{row: {scene: (objs, V (S, n_obj) bool)}} on the scored keys; rows SYS-M, SYSMW, NAIVE_STATE, RULEGATE (harness rule)"""
    import egb as E
    its = E.items_for(k)
    by = {}
    for q in keys:
        by.setdefault(q[0], []).append(q[1])
    out = {}
    for row, pat in STATE_FILES.items():
        D = {}
        for s, objs in by.items():
            it = its[s]
            hv = harness_vectors(pat.format(k=k, item=it['item']), it)
            D[s] = (objs, np.stack([hv[o] for o in objs], 1))
        out[row] = D
    return out


def boot_idx(n):
    return np.random.default_rng(0).integers(0, n, size=(NBOOT, n))


def pct(v):
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def hfd_from_vectors(D, recs, truth, samples):
    """per-recording sums [sum h, n moved, sum e, n stayed] of the share of the selected samples that is moved"""
    X = np.zeros((len(recs), 4))
    for i, s in enumerate(recs):
        objs, V = D[s]
        sh = V[samples].mean(0)
        y = np.array([truth[(s, o)] for o in objs]).astype(bool)
        X[i] = [sh[y].sum(), y.sum(), sh[~y].sum(), (~y).sum()]
    return X


def agg(X, idx=None):
    from scipy.stats import norm
    S = X[idx].sum(-2) if idx is not None else X.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        h, f = S[..., 0] / S[..., 1], S[..., 2] / S[..., 3]
    dp = norm.ppf((S[..., 0] + .5) / (S[..., 1] + 1)) - norm.ppf((S[..., 2] + .5) / (S[..., 3] + 1))
    return np.stack([h, f, dp], -1)


# ------------------------------------------------------------------------------------------------ golden checks
def golden():
    G = []

    def chk(name, ok, detail):
        G.append((name, bool(ok), detail)); print('GOLDEN %-4s %s: %s' % ('pass' if ok else 'FAIL', name, detail), flush=True)
    h = hashlib.sha256(open(OO + '/code/readout4.py', 'rb').read()).hexdigest()
    chk('readout4.py sha256', h == SHA, h[:16])
    assert not any(x.startswith('RFR_') for x in os.environ), 'clean environment'
    def skip(name):                   # T8 post-fix mode: a check against a PRE-FIX stored number is not applied (listed, not passed)
        print('GOLDEN skip %s: compares with a pre-fix stored value (post-fix mode)' % name, flush=True)
    # (1) tables/video_rows_r4.csv (C44 / C49 verified rows) rebuilt by the same scorer, every line, ALL126 and SUB groups
    import s3_tables4 as ST
    have = {}
    for line in ([] if POSTFIX else open(T + '/video_rows_r4.csv').read().splitlines()[1:]):
        c = line.split(',', 2)
        have.setdefault((c[0], c[2].split(',')[2]), []).append(c[2])
    n_ok = n_all = 0
    for (g, pt), lines in sorted(have.items()):
        if g == 'PROBES':
            continue
        k = int(pt[1:])
        names = [l.split(',')[1] for l in lines if l.split(',')[3] == 'all']
        names = [n for n in names if n != 'REAL']
        rows = [(n, 'T3r4/%s_p{k}.json' % n, ST.K[n]) for n in names]
        L = S4.score(rows, 'BASE', [k])[1:]
        n_all += 1; same = L == lines; n_ok += same
        chk('video_rows_r4 %s +%d (%d rows x 2 subsets)' % (g, k, len(names) + 1), same, 'identical lines' if same else
            'differs: %s' % [(a, b) for a, b in zip(L, lines) if a != b][:1])
    # (2) C44 system / naive rows on samples 0-2 and the Gate differences
    # (point estimates must agree to 3 decimals; CI ends were computed by V19's own scorer: tolerance .0015, printed exactly)
    tg = {0: dict(sys=(.564, .185), g012=((-.067, -.110, -.024), (.101, .053, .149)), gs0=((-.065, -.118, -.012), (.088, .022, .150))),
          2: dict(sys=(.724, .175), g012=((-.045, -.079, -.012), (-.004, -.039, .028)), gs0=((-.049, -.098, -.001), (.007, -.042, .052)))}
    if POSTFIX:
        skip('(1) video_rows_r4.csv lines'); skip('(2) C44 / V19 targets')
    for k in (() if POSTFIX else POINTS):
        t = tg[k]
        for ref, key in (('T0_NAIVE_012', 'g012'), ('NAIVE', 'gs0')):
            r = score_rows(['T0_SYS_012', ref], ref, k)
            if key == 'g012':
                a = (round(fnum(r['T0_SYS_012']['H3']), 3), round(fnum(r['T0_SYS_012']['F3']), 3))
                chk('C44 +%d system samples 0-2 H3/F3' % k, a == t['sys'], '%s target %s' % (a, t['sys']))
            for c, tt in zip(('dF3', 'dH3'), t[key]):
                v = [fnum(r['T0_SYS_012'][x]) for x in (c, c + '_lo', c + '_hi')]
                ok = round(v[0], 3) == tt[0] and abs(v[1] - tt[1]) <= .0015 and abs(v[2] - tt[2]) <= .0015
                chk('C44 / V19 +%d Gate %s vs %s' % (k, c, 'naive samples 0-2' if key == 'g012' else 'naive sample 0'), ok,
                    '%.4f [%.4f, %.4f] target %s' % (*v, tt))
    # (3) tables/sys_futures.csv, every row / diff line at +0, +2, +8, rebuilt by sys_belief_m (state level)
    want = [] if POSTFIX else [l for l in open(T + '/sys_futures.csv').read().splitlines() if l[:2] in ('0,', '2,', '8,') and l.count(',') == 7]
    for k in (0, 2, 8):
        SM, R, recs, V, X = state_ctx(k)
        if POSTFIX:
            skip('(3) sys_futures.csv +%d' % k)
        else:
            lines, conds = [], []
            SM.table(k, recs, V, X, lines, conds)
            w = [l for l in want if l.startswith('%d,' % k)]
            chk('sys_futures.csv +%d (%d lines)' % (k, len(w)), lines == w, 'identical' if lines == w else 'differs')
        # prefix property of the stored futures (C48: "the first K futures")
        okp = all(np.array_equal(R[s]['D'][(c, K)], R[s]['D'][(c, 4)][:K]) for s in R for c in ('SYS-M', 'SYSMW') for K in (1, 2))
        chk('+%d SYS-M / SYSMW K = 1, 2 draws are prefixes of the stored four' % k, okp, '126 recordings')
    # (4) one truth, one pin set: sel / y of the state code = the 1,007 video keys / pins_p{k} outcome
    for k in POINTS:
        SM, R, recs, V, X = state_ctx(k)
        keys, truth, _ = common_keys(['BASE'], k)
        st = {(s, o) for s in R for o, m in zip(R[s]['objs'], R[s]['sel']) if m}
        ty = all(bool(truth[(s, o)]) == bool(yy) for s in R for o, yy, m in zip(R[s]['objs'], R[s]['y'], R[s]['sel']) if m)
        chk('+%d state scored set = video 1,007 set; state truth = pins outcome' % k, st == set(keys) and ty,
            '%d vs %d objects, truth equal %s' % (len(st), len(keys), ty))
        # harness vectors of stored SYS-M / SYSMW / NAIVE samples = the ensemble moved matrix M of the drawn members
        S = state_rows(k, keys)
        bad = 0
        for s in R:
            r = R[s]; sel = r['sel']
            for row, c in (('SYS-M', 'SYS-M'), ('SYSMW', 'SYSMW'), ('NAIVE_STATE', 'NAIVE')):
                Mv = r['M'][r['D'][(c, 4)]][:, sel]
                objs, Vh = S[row][s]
                o_sel = [o for o, m in zip(r['objs'], sel) if m]
                assert sorted(o_sel) == sorted(objs)
                Vh = Vh[:, [objs.index(o) for o in o_sel]]
                bad += int(not np.array_equal(Mv, Vh))
        chk('+%d harness state vectors = ensemble moved matrix (SYS-M, SYSMW, NAIVE; 126 x 3)' % k, bad == 0, '%d recordings differ' % bad)
        # rule gate (C17 / C50) samples 0-2 per-sample H/F/d' as in tables/sys_rulegate.csv
        if POSTFIX:
            skip('(4) RULEGATE +%d = sys_rulegate.csv' % k); continue
        rg = [l.split(',') for l in open(T + '/sys_rulegate.csv') if l.startswith('%d,video1007,all,RULEGATE_K3,' % k)][0]
        recs_ = sorted(S['RULEGATE'])
        Xr = hfd_from_vectors(S['RULEGATE'], recs_, truth, slice(0, 3))
        pt = agg(Xr)
        ok = all(abs(pt[i] - float(rg[j])) < 5e-5 for i, j in ((0, 7), (1, 10), (2, 13)))
        chk('+%d RULEGATE samples 0-2 H/F/d\' = sys_rulegate.csv' % k, ok, '%.4f/%.4f/%.4f vs %s/%s/%s' % (*pt, rg[7], rg[10], rg[13]))
    # (5) upper bound of C27 (a) / C48: a member of the full ensemble matches (.897 / .849)
    if POSTFIX:
        skip('(5) ensemble upper bound .897 / .849')
    for k, tgt in (() if POSTFIX else ((0, .897), (2, .849))):
        SM, R, recs, V, X = state_ctx(k)
        ub = np.mean([((R[s]['M'][:, R[s]['sel']] != R[s]['y'][R[s]['sel']][None]).sum(1) == 0).any() for s in recs])
        chk('+%d ensemble upper bound (scored set)' % k, round(ub, 3) == tgt, '%.4f target %.3f' % (ub, tgt))
    return G


# ------------------------------------------------------------------------------------------------ audit input
def audit():
    A = {}
    if not os.path.exists(F_AUD):
        return A
    rows = [l for l in open(F_AUD).read().splitlines() if l and not l.startswith('#')]
    for r in csv.DictReader(rows):
        nm = AUDIT_NAME.get(r['row'], r['row'])
        A[(nm, r['point'], r['truth'], r['label'])] = r
    return A


def aud(A, row, k, truth, label):
    r = A.get((row, '+%d' % k, truth, label))
    return (r['share'], r['lo'], r['hi'], r['n_recordings']) if r else ('', '', '', '')


# ------------------------------------------------------------------------------------------------ R1
R1_ALL = ['METHOD', 'FROZEN_VIDEO', 'BASE', 'BASE_K4', 'LORA_D', 'P1', 'P2', 'P3', 'NAIVE', 'VACE14B', 'COGVX5BI2V', 'WANI2V14B', 'LTXV', 'LTXV4', 'COSMOS2B']
R1_HEAD = ['point', 'group', 'row', 'name', 'level', 'seeds_K', 'n_rec', 'n_objects', 'n_moved', 'n_stayed', 'H3', 'H3_lo', 'H3_hi',
           'F3', 'F3_lo', 'F3_hi', 'dprime', 'd_lo', 'd_hi', 'gone_stayed', 'gone_moved',
           'M_minus_row_dH3', 'dH3_lo', 'dH3_hi', 'M_minus_row_dF3', 'dF3_lo', 'dF3_hi', 'M_minus_row_dd', 'dd_lo', 'dd_hi',
           'method_loses_on', 'blind_shown_moved', 'blind_lo', 'blind_hi', 'blind_n_rec', 'note']


def r1_line(k, g, d, A, note=''):
    n = d['row']
    out = dict(point='+%d' % k, group=g, row=n, name=PLAIN.get(n, n), level='real frame + v4' if n == 'REAL' else 'picture + v4',
               seeds_K=d.get('_K', ''), n_rec=d['n_rec'], n_objects=d['n_pins'], n_moved=d['n_moved'], n_stayed=d['n_stayed'],
               H3=d['H3'], H3_lo=d['H3_lo'], H3_hi=d['H3_hi'], F3=d['F3'], F3_lo=d['F3_lo'], F3_hi=d['F3_hi'], dprime=d['d'],
               d_lo=d['d_lo'], d_hi=d['d_hi'], gone_stayed=d['gone_stayed'], gone_moved=d['gone_moved'], note=note)
    loses = []
    if d.get('vs') == 'METHOD' and n != 'METHOD':
        for c, o in (('dH3', 'M_minus_row_dH3'), ('dF3', 'M_minus_row_dF3'), ('dd', 'M_minus_row_dd')):
            v, lo, hi = fnum(d[c]), fnum(d[c + '_lo']), fnum(d[c + '_hi'])
            out[o], out[c + '_lo'], out[c + '_hi'] = '%.4f' % -v, '%.4f' % -hi, '%.4f' % -lo
        if fnum(out['M_minus_row_dH3']) < 0:
            loses.append('H3')
        if fnum(out['M_minus_row_dF3']) > 0:
            loses.append('F3 (more false alarms)')
        if fnum(out['M_minus_row_dd']) < 0:
            loses.append("d'")
    out['method_loses_on'] = '; '.join(loses)
    s = aud(A, n, k, 'moved', 'MOVED')
    out['blind_shown_moved'], out['blind_lo'], out['blind_hi'], out['blind_n_rec'] = s
    return out


def run_r1():
    A = audit()
    out = []
    for k in POINTS:
        mk = set(common_keys(['METHOD'], k)[0])
        allr, sub, pend = [], [], []
        for n in R1_ALL:
            r = load_row(n, k)
            if r is None:
                pend.append(n); continue
            (allr if mk <= {q for q, v in r[0].items() if len(v) >= r[2]} else sub).append(n)
        res = score_rows(allr, 'METHOD', k)
        for n in ['REAL'] + allr:
            d = res[n]; d['_K'] = 'real' if n == 'REAL' else load_row(n, k)[2]
            nt = {'BASE': 'seeds 0-2 as verified (C44)', 'BASE_K4': 'seeds 0-3 (seed 3: same settings as 0-2 by meta.json, generated Dec 9); '
                  'printed beside the verified row'}.get(n, '')
            out.append(r1_line(k, 'ALL126', d, A, nt))
        for n in sub:
            res = score_rows(['METHOD', 'BASE', n], 'METHOD', k)
            nt = ('subset row: BASE and METHOD recomputed on the same %s recordings' % res[n]['n_rec'])
            if n == 'WANI2V14B' and k == 2:
                nt += '; DESCRIPTIVE ONLY (irregular recording set, C49)'
            for m in ('REAL', 'METHOD', 'BASE', n):
                d = res[m]; d['_K'] = 'real' if m == 'REAL' else load_row(m, k)[2]
                out.append(r1_line(k, 'SUB_' + n, d, A, nt))
        # state level: our method's future 1, the rule gate (C50), naive physics; same 1,007 set and bootstrap recipe
        keys, truth, _ = common_keys(['METHOD'], k)
        S = state_rows(k, keys); recs = sorted(S['SYS-M']); idx = boot_idx(len(recs))
        Xs = {'METHOD_STATE': hfd_from_vectors(S['SYS-M'], recs, truth, slice(0, 1)),
              'RULEGATE': hfd_from_vectors(S['RULEGATE'], recs, truth, slice(0, 1)),
              'RULEGATE_K3': hfd_from_vectors(S['RULEGATE'], recs, truth, slice(0, 3)),
              'RULEGATE_A0': hfd_from_vectors(S['RULEGATE_A0'], recs, truth, slice(0, 1)),
              'NAIVE_STATE': hfd_from_vectors(S['NAIVE_STATE'], recs, truth, slice(0, 1))}
        P0, PB = agg(Xs['METHOD_STATE']), agg(Xs['METHOD_STATE'], idx)
        for n, X in Xs.items():
            pt, bs = agg(X), agg(X, idx)
            row = {c: '' for c in R1_HEAD}
            row.update(point='+%d' % k, group='STATE', row=n, name=PLAIN[n], level='state (no picture)',
                       seeds_K={'RULEGATE_K3': 3}.get(n, 1), n_rec=len(recs), n_objects=len(keys), n_moved=int(X[:, 1].sum()),
                       n_stayed=int(X[:, 3].sum()))
            for j, (c, lo, hi) in enumerate((('H3', 'H3_lo', 'H3_hi'), ('F3', 'F3_lo', 'F3_hi'), ('dprime', 'd_lo', 'd_hi'))):
                l_, h_ = pct(bs[:, j]); row[c], row[lo], row[hi] = '%.4f' % pt[j], '%.4f' % l_, '%.4f' % h_
            if n != 'METHOD_STATE':
                loses = []
                for j, (c, lo, hi) in enumerate((('M_minus_row_dH3', 'dH3_lo', 'dH3_hi'), ('M_minus_row_dF3', 'dF3_lo', 'dF3_hi'),
                                                 ('M_minus_row_dd', 'dd_lo', 'dd_hi'))):
                    l_, h_ = pct(PB[:, j] - bs[:, j]); v = P0[j] - pt[j]
                    row[c], row[lo], row[hi] = '%.4f' % v, '%.4f' % l_, '%.4f' % h_
                    if (j == 1 and v > 0) or (j != 1 and v < 0):
                        loses.append(['H', 'F (more false alarms)', "d'"][j])
                row['method_loses_on'] = '; '.join(loses)
            row['note'] = 'state level: vector of the sampled state (harness rule); METHOD_STATE paired on the same recordings'
            out.append(row)
        # second outcome "fell" (tilt > 45 deg) at state level (C48 R1 addendum): the read-out cannot tell fell from moved
        FD = fell_data(k, keys)
        XF = {}
        for row_, nm in (('SYS-M', 'METHOD_STATE_FELL'), ('NAIVE_STATE', 'NAIVE_STATE_FELL'), ('RULEGATE', 'RULEGATE_FELL'),
                         ('RULEGATE_A0', 'RULEGATE_A0_FELL')):
            X = np.zeros((len(recs), 4))
            for i, sc in enumerate(recs):
                objs, mv, fl, tf, tm = FD[row_][sc]
                sh = fl[0].astype(float)
                X[i] = [sh[tf].sum(), tf.sum(), sh[~tf].sum(), (~tf).sum()]
            XF[nm] = X
        PF, PFB = agg(XF['METHOD_STATE_FELL']), agg(XF['METHOD_STATE_FELL'], idx)
        for nm, X in XF.items():
            pt, bs = agg(X), agg(X, idx)
            row = {c: '' for c in R1_HEAD}
            row.update(point='+%d' % k, group='STATE_FELL', row=nm, name=PLAIN[nm.replace('_FELL', '')] + '; outcome FELL (tilt > 45 deg)',
                       level='state (no picture)', seeds_K=1, n_rec=len(recs), n_objects=len(keys), n_moved=int(X[:, 1].sum()),
                       n_stayed=int(X[:, 3].sum()))
            for j, (c, lo, hi) in enumerate((('H3', 'H3_lo', 'H3_hi'), ('F3', 'F3_lo', 'F3_hi'), ('dprime', 'd_lo', 'd_hi'))):
                l_, h_ = pct(bs[:, j]); row[c], row[lo], row[hi] = '%.4f' % pt[j], '%.4f' % l_, '%.4f' % h_
            if nm != 'METHOD_STATE_FELL':
                loses = []
                for j, (c, lo, hi) in enumerate((('M_minus_row_dH3', 'dH3_lo', 'dH3_hi'), ('M_minus_row_dF3', 'dF3_lo', 'dF3_hi'),
                                                 ('M_minus_row_dd', 'dd_lo', 'dd_hi'))):
                    l_, h_ = pct(PFB[:, j] - bs[:, j]); v = PF[j] - pt[j]
                    row[c], row[lo], row[hi] = '%.4f' % v, '%.4f' % l_, '%.4f' % h_
                    if (j == 1 and v > 0) or (j != 1 and v < 0):
                        loses.append(['H', 'F (more false alarms)', "d'"][j])
                row['method_loses_on'] = '; '.join(loses)
            row['note'] = ('n_moved / n_stayed here = truly fallen / not fallen objects; hit = the sampled state tilts the object > 45 deg; '
                           'false alarm = it does so to an object that did not fall')
            out.append(row)
        # limit (DK2 finding, recomputed): moved objects that end with tilt <= 45 deg (slide or lean while standing)
        a = sum(int((FD['SYS-M'][sc][1][0] & ~FD['SYS-M'][sc][2][0]).sum()) for sc in recs)
        b = sum(int(FD['SYS-M'][sc][1][0].sum()) for sc in recs)
        c_ = sum(int((FD['SYS-M'][sc][4] & ~FD['SYS-M'][sc][3]).sum()) for sc in recs)
        d_ = sum(int(FD['SYS-M'][sc][4].sum()) for sc in recs)
        for nm, num, den, txt in (('LIMIT_METHOD_MOVED_NOT_FELL', a, b, "objects our method's future 1 moves"),
                                  ('LIMIT_REAL_MOVED_NOT_FELL', c_, d_, 'objects that really moved')):
            row = {c: '' for c in R1_HEAD}
            row.update(point='+%d' % k, group='LIMIT', row=nm, name='share of %s that end with tilt <= 45 deg (slide / lean, drawn standing)' % txt,
                       level='state (no picture)', n_rec=len(recs), n_objects=den, H3='%.4f' % (num / den),
                       note='%d of %d; value in column H3 (a share, not a hit rate); harness tilt from the scoring reference pose, scored 1,007 set '
                       '(reports_w/DK2_render_defect.md measured from the point\'s last seen frame: +0 135/358 and 27/399, +2 114/418 and 48/398)' % (num, den))
            out.append(row)
        for n in pend:
            row = {c: '' for c in R1_HEAD}
            row.update(point='+%d' % k, group='PENDING', row=n, name=PLAIN.get(n, n), note='pending: no clips read with v4 yet')
            out.append(row)
    with wopen(F_R1, 'w', newline='') as fh:
        w = csv.DictWriter(fh, R1_HEAD); w.writeheader(); w.writerows(out)
    print('wrote', F_R1, len(out), 'rows')
    return out


# ------------------------------------------------------------------------------------------------ R2
R2_HEAD = ['point', 'row', 'name', 'level', 'K', 'K_available', 'n_rec', 'coverage', 'lo', 'hi', 'method_state_same_recs',
           'M_state_minus_row', 'diff_lo', 'diff_hi', 'method_picture_same_recs', 'M_picture_minus_row', 'pdiff_lo', 'pdiff_hi', 'note']


def match_video(gen, keys, truth, K):
    """{scene: bool array (K,)}: sample j matches iff (v4 class != STAYED) == truth on every scored object of the recording"""
    by = {}
    for q in keys:
        by.setdefault(q[0], []).append(q)
    out = {}
    for s, qs in by.items():
        if not all(q in gen and len(gen[q]) >= K for q in qs):
            continue
        m = np.ones(K, bool)
        for q in qs:
            m &= np.array([c != 'STAYED' for c in gen[q][:K]]) == bool(truth[q])
        out[s] = m
    return out


def method_pictures(k, keys, truth):
    """{scene: [m1, m2, m3, m4]} for the method's four futures through scene-memory picture + v4: future 1 = SYS sample 0 picture
    (T3r4/T0_SYS sample 0), futures 2-4 = sys/t0/SYSM pictures (T3r4_s4/SYSM_F; recordings with an absent future, i.e. a future whose
    moved vector repeats an earlier one (sys/t0/SYSM/ABSENT.json), from T3r4_s4/SYSM_FA). Absent future -> None (no new future)."""
    by = {}
    for q in keys:
        by.setdefault(q[0], []).append(q)
    g1 = load_row('METHOD', k)[0]
    m1 = match_video(g1, keys, truth, 1)
    F = {}
    fa = OUTD + '/SYSM_F_p%d.json' % k; fb = OUTD + '/SYSM_FA_p%d.json' % k
    full = jload(fa) if os.path.exists(fa) else None
    part = jload(fb) if os.path.exists(fb) else None
    n_full = n_part = 0
    for s, qs in by.items():
        if s not in m1:
            continue
        v = [bool(m1[s][0])]
        src = None
        if full is not None and all(len(full['per_sample'].get('%s|%d' % q, [])) == 3 for q in qs):
            src, labs = full, ['1', '2', '3']; n_full += 1
        elif part is not None and s in part.get('labels', {}) and all(len(part['per_sample'].get('%s|%d' % q, [])) == len(part['labels'][s]) for q in qs):
            src, labs = part, part['labels'][s]; n_part += 1
        ab = json.load(open(DATA + '/sys/t0/SYSM/ABSENT.json'))['absent'].get('p%d' % k, {})
        if src is None and full is not None and sorted(ab.get(s, [])) == [2, 3, 4]:
            v += [None, None, None]; n_part += 1      # only one distinct future exists: futures 2-4 repeat it
        if src is not None:
            for j in ('1', '2', '3'):
                if j not in labs:
                    v.append(None); continue
                i = labs.index(j)
                v.append(all((src['per_sample']['%s|%d' % q][i] != 'STAYED') == bool(truth[q]) for q in qs))
        F[s] = v
    note = ('futures 2-4 from sys/t0/SYSM pictures: %d recordings complete, %d with absent futures (repeat an earlier future, '
            'ABSENT.json), %d recordings future 1 only' % (n_full, n_part, sum(len(v) == 1 for v in F.values())))
    if full is None:
        note = 'futures 2-4 pictures not yet read'
    return F, note


def match_state(D, truth, K):
    out = {}
    for s, (objs, V) in D.items():
        y = np.array([truth[(s, o)] for o in objs]).astype(bool)
        out[s] = (V[:K] == y[None]).all(1)
    return out


def run_r2():
    out = []
    for k in POINTS:
        keys, truth, real = common_keys(['METHOD'], k)
        SM, R, recs, V, X = state_ctx(k)
        S = state_rows(k, keys)
        mst = match_state(S['SYS-M'], truth, 4)
        M_by_K = {K: {s: bool(v[:K].any()) for s, v in mst.items()} for K in range(1, 5)}
        MPF, mp_note = method_pictures(k, keys, truth)
        Kp = max(len(v) for v in MPF.values())
        MP_by_K = {K: {s: any(x is True for x in v[:K]) for s, v in MPF.items() if len(v) >= K} for K in range(1, Kp + 1)}

        def emit(row, name, level, K, Kav, mres, note=''):
            rs = sorted(mres)
            if not rs:
                return
            v = np.array([float(mres[s]) for s in rs]); idx = boot_idx(len(rs))
            lo, hi = pct(v[idx].mean(1))
            ms = np.array([float(M_by_K[min(K, 4)][s]) for s in rs])
            dv = ms - v; dlo, dhi = pct(dv[idx].mean(1))
            same = row == 'SYS-M'
            o = dict(point='+%d' % k, row=row, name=name, level=level, K=K, K_available=Kav, n_rec=len(rs),
                     coverage='%.4f' % v.mean(), lo='%.4f' % lo, hi='%.4f' % hi, method_state_same_recs='%.4f' % ms.mean(),
                     M_state_minus_row='' if same else '%.4f' % dv.mean(), diff_lo='' if same else '%.4f' % dlo,
                     diff_hi='' if same else '%.4f' % dhi, note=note)
            if K in MP_by_K and row != 'METHOD' and all(s in MP_by_K[K] for s in rs):
                mp = np.array([float(MP_by_K[K][s]) for s in rs]); dp = mp - v; plo, phi = pct(dp[idx].mean(1))
                o.update(method_picture_same_recs='%.4f' % mp.mean(), M_picture_minus_row='%.4f' % dp.mean(), pdiff_lo='%.4f' % plo,
                         pdiff_hi='%.4f' % phi)
            out.append(o)
        # state rows (vector of the sampled state; harness rule = ensemble matrix, golden (4))
        for row, nm in (('SYS-M', PLAIN['SYS-M']), ('SYSMW', PLAIN['SYSMW']), ('NAIVE_STATE', 'naive physics (state level, first K of the 4 rendered draws)'),
                        ('RULEGATE', 'rule gate on the corrected-pin filter (fixed threshold), state level'),
                        ('RULEGATE_A0', 'rule gate (fixed threshold, same filter as ours), state level')):
            m = match_state(S[row], truth, 4)
            for K in range(1, 5):
                nt = ''
                if row in ('RULEGATE', 'RULEGATE_A0'):
                    nd = np.mean([len({x.tobytes() for x in S[row][s][1]}) for s in S[row]])
                    nt = 'its 4 samples are min-mismatch draws for one decision (mean %.2f distinct moved-vectors of 4): K > 1 adds little by construction' % nd
                emit(row, nm, 'state', K, 4, {s: bool(v[:K].any()) for s, v in m.items()}, nt)
        for K in (1, 2, 4):   # sys_futures.csv's NAIVE: an independent weighted draw for each K (not the first K of the four)
            emit('NAIVE_STATE_CSV', 'naive physics (state level, independent draw per K as in sys_futures.csv)', 'state', K, 4,
                 {s: bool(V[('NAIVE', 'cov_K%d' % K)][i]) for i, s in enumerate(recs)}, 'reproduced from sys_futures.csv (golden 3); not nested in K')
        # upper bound: the full ensemble holds a matching member (scored set; and all objects of the recording)
        ub = {s: bool(((R[s]['M'][:, R[s]['sel']] != R[s]['y'][R[s]['sel']][None]).sum(1) == 0).any()) for s in recs}
        ua = {s: bool(((R[s]['M'] != R[s]['y'][None]).sum(1) == 0).any()) for s in recs}
        emit('UPPER_BOUND', 'full physics ensemble contains a matching member (scored set)', 'state', 1000, 1000, ub, 'C27 (a) / C48 definition')
        emit('UPPER_BOUND_ALLOBJ', 'same, on every object of the recording (not only the scored set)', 'state', 1000, 1000, ua,
             'variant: objects outside the 1,007 set included')
        # picture / video rows through read-out v4 at the K each has
        emit('REAL', 'real return frame (ceiling of the read-out)', 'real frame + v4', 1, 1,
             {s: bool(v[0]) for s, v in match_video({q: [real[q]] for q in keys}, keys, truth, 1).items()})
        for K in range(1, 5):
            if K <= Kp:
                emit('METHOD', 'our method (pictures of futures 1..K)', 'picture + v4', K, Kp, MP_by_K[K], mp_note)
            else:
                out.append(dict(point='+%d' % k, row='METHOD', name='our method (pictures, futures 1..K)', level='picture + v4', K=K,
                                K_available=Kp, note='pending: pictures of futures 2-4 not yet read'))
        vrows = [('NAIVE_K4', 4), ('BASE_K4', 4), ('BASE', 3), ('LORA_D', 3), ('P1_K2', 2), ('P2_K2', 2),
                 ('P3_K2', 2), ('P1', 1), ('P2', 1), ('P3', 1), ('VACE14B', 2), ('COGVX5BI2V', 2), ('WANI2V14B', 2), ('FROZEN_VIDEO', 1),
                 ('LTXV4', 4), ('LTXV', 2), ('COSMOS2B', 2)]
        done = set()
        for n, Kmax in vrows:
            base = n.split('_K')[0]
            if base in done:
                continue
            r = load_row(n, k)
            if r is None:
                if n in ('LTXV', 'LTXV4', 'COSMOS2B'):
                    out.append(dict(point='+%d' % k, row=n, name=PLAIN[n], level='picture + v4',
                                    note='pending: seeds 2-3 not yet read (read --only LTXV_S23)' if n == 'LTXV4' else 'pending: no clips read'))
                continue
            gen, _, Kf, _ = r
            done.add(base)
            nt = ''
            if n == 'WANI2V14B' and k == 2:
                nt = 'DESCRIPTIVE ONLY (irregular recording set, C49)'
            for K in range(1, Kf + 1):
                m = match_video(gen, keys, truth, K)
                emit(base, 'naive physics (first K of 4 samples, same renderer)' if base == 'NAIVE' else PLAIN.get(base, base), 'picture + v4', K, Kf,
                     {s: bool(v.any()) for s, v in m.items()}, nt)
    with wopen(F_R2, 'w', newline='') as fh:
        w = csv.DictWriter(fh, R2_HEAD); w.writeheader(); w.writerows(out)
    print('wrote', F_R2, len(out), 'rows')
    return out


# ------------------------------------------------------------------------------------------------ R3
R3_HEAD = ['point', 'group', 'row', 'name', 'level', 'n_rec', 'n_stayed', 'F3', 'F3_lo', 'F3_hi', 'M_minus_row_dF3', 'dF3_lo', 'dF3_hi',
           'method_has_more_false_alarms', 'gone_altered_on_stayed', 'gone_altered_on_moved', 'blind_stayed_seen_moved', 'b1_lo', 'b1_hi',
           'blind_stayed_gone_altered', 'blind_moved_gone_altered', 'blind_moved_shown_moved', 'blind_n_rec', 'note']
R3_ROWS = ('REAL', 'METHOD', 'NAIVE', 'P1', 'P2', 'P3', 'VACE14B', 'BASE', 'BASE_K4', 'FROZEN_VIDEO', 'LORA_D', 'COGVX5BI2V', 'WANI2V14B', 'LTXV', 'LTXV4',
           'COSMOS2B', 'METHOD_STATE', 'RULEGATE_A0', 'RULEGATE', 'RULEGATE_K3', 'NAIVE_STATE')


def run_r3():
    A = audit()
    R1 = list(csv.DictReader(open(F_R1)))
    out = []
    for r in R1:
        if r['row'] not in R3_ROWS or r['group'] == 'PENDING':
            continue
        if r['group'].startswith('SUB_') and r['row'] != r['group'][4:]:
            continue
        k = int(r['point'][1:])
        o = {c: '' for c in R3_HEAD}
        o.update(point=r['point'], group=r['group'], row=r['row'], name=r['name'], level=r['level'], n_rec=r['n_rec'], n_stayed=r['n_stayed'],
                 F3=r['F3'], F3_lo=r['F3_lo'], F3_hi=r['F3_hi'], M_minus_row_dF3=r['M_minus_row_dF3'], dF3_lo=r['dF3_lo'],
                 dF3_hi=r['dF3_hi'], gone_altered_on_stayed=r['gone_stayed'], gone_altered_on_moved=r['gone_moved'], note=r['note'])
        if r['M_minus_row_dF3']:
            o['method_has_more_false_alarms'] = 'YES' if fnum(r['M_minus_row_dF3']) > 0 else 'no'
        a = aud(A, r['row'], k, 'stayed', 'MOVED')
        o['blind_stayed_seen_moved'], o['b1_lo'], o['b1_hi'], o['blind_n_rec'] = a
        o['blind_stayed_gone_altered'] = aud(A, r['row'], k, 'stayed', 'GONE_ALTERED')[0]
        o['blind_moved_gone_altered'] = aud(A, r['row'], k, 'moved', 'GONE_ALTERED')[0]
        o['blind_moved_shown_moved'] = aud(A, r['row'], k, 'moved', 'MOVED')[0]
        if r['level'].startswith('state'):
            o['note'] = 'state level (no picture): F = share of truly-stayed objects the sampled state moves'
        out.append(o)
    with wopen(F_R3, 'w', newline='') as fh:
        w = csv.DictWriter(fh, R3_HEAD); w.writeheader(); w.writerows(out)
    print('wrote', F_R3, len(out), 'rows')
    return out


# ------------------------------------------------------------------------------------------------ ablations
AB_HEAD = ['ablation', 'point', 'level', 'row', 'name', 'metric', 'value', 'lo', 'hi', 'n_rec', 'note']


def run_ablations():
    R1 = list(csv.DictReader(open(F_R1))); R2 = list(csv.DictReader(open(F_R2)))
    out = []

    def add(ab, pt, lvl, row, met, v, lo='', hi='', n='', note=''):
        out.append(dict(ablation=ab, point=pt, level=lvl, row=row, name=PLAIN.get(row, row), metric=met, value=v, lo=lo, hi=hi, n_rec=n, note=note))
    for r in R1:
        if r['group'] in ('ALL126', 'STATE') and r['row'] in ('NAIVE', 'BASE', 'RULEGATE', 'NAIVE_STATE', 'RULEGATE_A0'):
            ab = {'NAIVE': 'no gate (naive physics, same renderer)', 'BASE': 'no physics (video model only)',
                  'RULEGATE': 'learned gate -> rule gate (fixed threshold)', 'NAIVE_STATE': 'no gate (state level)',
                  'RULEGATE_A0': 'learned gate -> rule gate (fixed threshold, same filter as ours)'}[r['row']]
            for m, c in (('method minus row H3', 'M_minus_row_dH3'), ('method minus row F3', 'M_minus_row_dF3'), ("method minus row d'", 'M_minus_row_dd')):
                lo, hi = {'M_minus_row_dH3': ('dH3_lo', 'dH3_hi'), 'M_minus_row_dF3': ('dF3_lo', 'dF3_hi'), 'M_minus_row_dd': ('dd_lo', 'dd_hi')}[c]
                add(ab, r['point'], r['level'], r['row'], m, r[c], r[lo], r[hi], r['n_rec'])
    for r in R2:
        if r['row'] in ('SYSMW', 'NAIVE_STATE') and r['coverage']:
            add('no gate (coverage)', r['point'], 'state', r['row'], 'coverage@%s; method minus row' % r['K'], r['M_state_minus_row'],
                r['diff_lo'], r['diff_hi'], r['n_rec'], 'row coverage %s' % r['coverage'])
    # no scene memory: render-LoRA rows CV750 (five folds, sample 0) against the scene-memory pictures of the same states
    for k in POINTS:
        names = [n for n in ('METHOD', 'NAIVE', 'T0_GT', 'CV750_SYS', 'CV750_NAIVE', 'CV750_GT') if load_row(n, k) is not None]
        if not any(n.startswith('CV750') for n in names):
            add('no scene memory (render-LoRA)', '+%d' % k, 'picture + v4', 'CV750_*', 'pending', '', note='CV750 clips not yet read with v4')
            continue
        res = score_rows(names, 'METHOD', k)
        for n in ['REAL'] + names:
            d = res[n]
            for c in ('H3', 'F3', 'd', 'gone_stayed', 'gone_moved'):
                add('no scene memory (render-LoRA)', '+%d' % k, 'picture + v4', n, c, d[c], d.get(c + '_lo', ''), d.get(c + '_hi', ''), d['n_rec'])
            if d.get('vs') == 'METHOD':
                for c in ('dH3', 'dF3', 'dd'):
                    add('no scene memory (render-LoRA)', '+%d' % k, 'picture + v4', n, 'method minus row ' + c, '%.4f' % -fnum(d[c]),
                        '%.4f' % -fnum(d[c + '_hi']), '%.4f' % -fnum(d[c + '_lo']), d['n_rec'])
        keys, truth, _ = common_keys(names, k)
        for n in ('CV750_SYS', 'METHOD'):
            m = match_video(load_row(n, k)[0], keys, truth, 1)
            v = np.array([float(m[s][0]) for s in sorted(m)]); lo, hi = pct(v[boot_idx(len(v))].mean(1))
            add('no scene memory (render-LoRA)', '+%d' % k, 'picture + v4', n, 'coverage@1', '%.4f' % v.mean(), '%.4f' % lo, '%.4f' % hi, len(v))
    # K = 1 against the mean over the four futures (state level), and the points +0 / +2 / +8
    for k in (0, 2, 8):
        SM, R, recs, V, X = state_ctx(k)
        idx = boot_idx(len(recs))
        X1 = np.zeros((len(recs), 4))
        for i, s in enumerate(recs):
            r = R[s]; Ms = r['M'][:, r['sel']]; ys = r['y'][r['sel']]
            sh = Ms[r['D'][('SYS-M', 4)][0]].astype(float)
            X1[i] = [sh[ys].sum(), ys.sum(), sh[~ys].sum(), (~ys).sum()]
        p1, b1 = agg(X1), agg(X1, idx); p4, b4 = agg(X['SYS-M']), agg(X['SYS-M'], idx)
        for j, m in enumerate(('H', 'F', "d'")):
            add('K = 1 against the four futures', '+%d' % k, 'state', 'SYS-M', m + ' future 1', '%.4f' % p1[j], *['%.4f' % x for x in pct(b1[:, j])], len(recs))
            add('K = 1 against the four futures', '+%d' % k, 'state', 'SYS-M', m + ' mean over futures 1-4', '%.4f' % p4[j], *['%.4f' % x for x in pct(b4[:, j])], len(recs))
            add('K = 1 against the four futures', '+%d' % k, 'state', 'SYS-M', m + ' future 1 minus mean of 4', '%.4f' % (p1[j] - p4[j]),
                *['%.4f' % x for x in pct(b1[:, j] - b4[:, j])], len(recs))
        for K in (1, 4):
            v = V[('SYS-M', 'cov_K%d' % K)]
            add('points +0 / +2 / +8', '+%d' % k, 'state', 'SYS-M', 'coverage@%d' % K, '%.4f' % v.mean(), *['%.4f' % x for x in pct(v[idx].mean(1))], len(recs))
        if k == 8:
            names = [n for n in ('METHOD', 'NAIVE') if load_row(n, 8) is not None]
            if names:
                res = score_rows(names, 'METHOD', 8)
                for n in names:
                    for c in ('H3', 'F3', 'd'):
                        add('points +0 / +2 / +8', '+8', 'picture + v4', n, c, res[n][c], res[n][c + '_lo'], res[n][c + '_hi'], res[n]['n_rec'],
                            'sample 0 pictures, all %s recordings' % res[n]['n_rec'])
            else:
                add('points +0 / +2 / +8', '+8', 'picture + v4', 'METHOD', 'pending', '', note='+8 pictures not yet read with v4')
    for k in POINTS:   # the same comparison through the pictures (recordings whose four future pictures all exist)
        if load_row('METHOD_K4', k) is None:
            add('K = 1 against the four futures', '+%d' % k, 'picture + v4', 'METHOD_K4', 'pending', '', note='future 2-4 pictures not read')
            continue
        res = score_rows(['METHOD', 'METHOD_K4'], 'METHOD', k)
        for n, lab in (('METHOD', 'future 1'), ('METHOD_K4', 'mean over futures 1-4')):
            for c in ('H3', 'F3', 'd'):
                add('K = 1 against the four futures', '+%d' % k, 'picture + v4', n, '%s %s' % (c, lab), res[n][c], res[n][c + '_lo'],
                    res[n][c + '_hi'], res[n]['n_rec'], 'recordings with all four future pictures')
        for c in ('dH3', 'dF3', 'dd'):
            d = res['METHOD_K4']
            add('K = 1 against the four futures', '+%d' % k, 'picture + v4', 'METHOD_K4', '%s future 1 minus mean of 4' % c, '%.4f' % -fnum(d[c]),
                '%.4f' % -fnum(d[c + '_hi']), '%.4f' % -fnum(d[c + '_lo']), d['n_rec'])
    for r in R1:
        if r['row'] == 'METHOD' and r['group'] == 'ALL126':
            for c in ('H3', 'F3', 'dprime'):
                lo, hi = {'H3': ('H3_lo', 'H3_hi'), 'F3': ('F3_lo', 'F3_hi'), 'dprime': ('d_lo', 'd_hi')}[c]
                add('points +0 / +2 / +8', r['point'], 'picture + v4', 'METHOD', c, r[c], r[lo], r[hi], r['n_rec'])
    with wopen(F_AB, 'w', newline='') as fh:
        w = csv.DictWriter(fh, AB_HEAD); w.writeheader(); w.writerows(out)
    print('wrote', F_AB, len(out), 'rows')
    return out



# ------------------------------------------------------------------------------------------------ blind whole-frame classes (C45 second pass)
F_FR = T + '/blind_frame_classes.csv'
EXPORT = '/global/cfs/cdirs/m4999/rfr_oov2_handoff/export/final'
FA = DATA + '/probes/final_audit'


def run_frames():
    """whole-frame judgement of the six audited rows (second pass of the blind audit, decision C45 / C49): hashes checked against
    probes/final_audit/HASHES.txt, clip ids joined to rows by the clip index files; no truth is used"""
    H = {l.split()[1]: l.split()[0] for l in open(FA + '/HASHES.txt') if l.strip()}
    parts = (('pass2_partA_blind.csv', 'partA_clip_index.csv', 'clip', 'frame', 'n_lying', 'A'),
             ('pass2_partB_blind.csv', 'frames_index_partB.csv', 'frame', 'whole_frame', 'n_lying_recognisable', 'B'))
    rows = []
    for lab, idx, key, fcol, lcol, who in parts:
        h = hashlib.sha256(open(FA + '/' + lab, 'rb').read()).hexdigest()
        assert h == H[lab], ('hash differs', lab)
        ix = {r[key]: r['row'] for r in csv.DictReader(open(FA + '/' + idx))}
        C = {}
        for r in csv.DictReader(open(FA + '/' + lab)):
            row = ix[r[key]]
            c = C.setdefault(row, dict(n=0, plausible=0, minor=0, broken=0, computer=0, other=0, lying=0))
            c['n'] += 1
            f = r[fcol].strip().lower()
            k = {'plausible photo': 'plausible', 'minor artefacts': 'minor', 'broken': 'broken', 'computer render': 'computer'}.get(f, 'other')
            c[k] += 1
            try:
                c['lying'] += int(r[lcol])
            except ValueError:
                pass
        for row, c in C.items():
            rows.append(dict(row=row, name=PLAIN.get(AUDIT_NAME.get(row, row), row) if row != 'T0_SYS' else PLAIN['METHOD'], n_clips=c['n'],
                             plausible=c['plausible'], minor=c['minor'], broken=c['broken'], computer_render=c['computer'],
                             other_label=c['other'], lying_pins_counted=c['lying'], labeller=who, source='probes/final_audit/' + lab,
                             source_sha256=h, index_file='probes/final_audit/' + idx))
    with wopen(F_FR, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print('wrote', F_FR, len(rows), 'rows')
    return rows


# ------------------------------------------------------------------------------------------------ power check for the TEST pre-registration
F_PW = T + '/prereg_power.csv'


def rec_sums(name, k, keys, truth, recs):
    """per-recording [sum h, n moved, sum e, n stayed] of a picture row (C26a (i) object values) on the scored keys"""
    gen, real, K, _ = load_row(name, k)
    vals = {q: S4.object_values(gen[q][:K], real[q], truth[q]) for q in keys}
    X = S4.per_rec_sums(vals, truth, keys, recs)
    return X[:, :4]


def run_power(nsub=2000, nb=1000):
    t0 = time.time()
    D = {}   # name -> per-recording array (n_rec, 4) for rates, or (n_rec,) for coverage
    recs = None
    for k in POINTS:
        keys, truth, real = common_keys(['METHOD', 'BASE_S0', 'LTXV_S0', 'VACE14B_S0', 'NAIVE'], k)
        rk = sorted({q[0] for q in keys})
        assert len(rk) == 126, (k, len(rk))
        recs = rk
        for n in ('METHOD', 'BASE_S0', 'LTXV_S0', 'VACE14B_S0', 'NAIVE', 'FROZEN_VIDEO'):
            D[(n, k)] = rec_sums(n, k, keys, truth, rk)
        Xr = np.zeros((len(rk), 4)); ix = {s_: i for i, s_ in enumerate(rk)}
        for q in keys:
            v = float(real[q] != 'STAYED'); a = Xr[ix[q[0]]]
            if truth[q] == 1:
                a[0] += v; a[1] += 1
            else:
                a[2] += v; a[3] += 1
        D[('REAL', k)] = Xr
        MPF, _ = method_pictures(k, keys, truth)
        D[('COV_METHOD', k)] = np.array([float(any(x is True for x in MPF[s_][:4])) for s_ in rk])
        for n in ('BASE_K4', 'LTXV4'):
            m = match_video(load_row(n, k)[0], keys, truth, 4)
            D[('COV_' + n, k)] = np.array([float(m[s_].any()) for s_ in rk])
        SM, R, srecs, V, X = state_ctx(k)
        assert srecs == rk
        D[('SCOV_SYSM4', k)] = V[('SYS-M', 'cov_K4')]; D[('SCOV_SYSMW4', k)] = V[('SYSMW', 'cov_K4')]
        S = state_rows(k, keys)
        for row, nm in (('SYS-M', 'SM'), ('RULEGATE', 'RG'), ('RULEGATE_A0', 'RGA0')):
            m = match_state(S[row], truth, 1)
            D[('SCOV1_' + nm, k)] = np.array([float(m[s_][0]) for s_ in rk])
        FD = fell_data(k, keys)
        for row, nm in (('SYS-M', 'FELL_M'), ('NAIVE_STATE', 'FELL_N')):
            Xf = np.zeros((len(rk), 4))
            for i, s_ in enumerate(rk):
                objs, mv, fl, tf, tm = FD[row][s_]; sh = fl[0].astype(float)
                Xf[i] = [sh[tf].sum(), tf.sum(), sh[~tf].sum(), (~tf).sum()]
            D[(nm, k)] = Xf
    print('power: per-recording data ready %.0fs' % (time.time() - t0), flush=True)

    def dp(X):   # X (..., n, 4) -> d' of sums
        return agg(X, None)[..., 2] if X.ndim == 2 else agg_last(X)[..., 2]

    def agg_last(X):
        from scipy.stats import norm
        S_ = X.sum(-2)
        with np.errstate(invalid='ignore', divide='ignore'):
            h, f = S_[..., 0] / S_[..., 1], S_[..., 2] / S_[..., 3]
        d = norm.ppf((S_[..., 0] + .5) / (S_[..., 1] + 1)) - norm.ppf((S_[..., 2] + .5) / (S_[..., 3] + 1))
        return np.stack([h, f, d], -1)
    # conditions: (id, text, kind, args, rule)
    C = [('A1', "d' method - d' base VACE-1.3B seed 0, +0, CI above 0", 'rate', ('METHOD', 'BASE_S0', 0, 2), 'lo>0'),
         ('A2', "d' method - d' LTX-Video seed 0, +0, CI above 0", 'rate', ('METHOD', 'LTXV_S0', 0, 2), 'lo>0'),
         ('A3', "d' method - d' VACE-14B seed 0, +0, CI above 0", 'rate', ('METHOD', 'VACE14B_S0', 0, 2), 'lo>0'),
         ('A4', 'H3 method - H3 base seed 0, +0, >= .30 and CI above 0', 'rate', ('METHOD', 'BASE_S0', 0, 0), 'pt>=.30&lo>0'),
         ('A5', "d' method - d' base seed 0, +2, CI above 0", 'rate', ('METHOD', 'BASE_S0', 2, 2), 'lo>0'),
         ('B1', 'coverage@4 pictures method - base (4 seeds), +0, CI above 0', 'cov', ('COV_METHOD', 'COV_BASE_K4', 0), 'lo>0'),
         ('B2', 'coverage@4 pictures method - base (4 seeds), +2, CI above 0', 'cov', ('COV_METHOD', 'COV_BASE_K4', 2), 'lo>0'),
         ('B3', 'coverage@4 pictures method - LTX-Video (4 seeds), +0, CI above 0', 'cov', ('COV_METHOD', 'COV_LTXV4', 0), 'lo>0'),
         ('B4', 'coverage@4 pictures method - LTX-Video (4 seeds), +2, CI above 0', 'cov', ('COV_METHOD', 'COV_LTXV4', 2), 'lo>0'),
         ('B5', 'coverage@4 state method - without the gate (SYSMW), +0, CI above 0', 'cov', ('SCOV_SYSM4', 'SCOV_SYSMW4', 0), 'lo>0'),
         ('C1', 'F3 method - F3 naive sample 0 (same renderer), +0, CI below 0', 'rate', ('METHOD', 'NAIVE', 0, 1), 'hi<0'),
         ('C2', 'F3 method - F3 naive sample 0 (same renderer), +2, CI below 0', 'rate', ('METHOD', 'NAIVE', 2, 1), 'hi<0'),
         ('C3', 'F3 method - F3 VACE-14B seed 0, +0, CI below 0', 'rate', ('METHOD', 'VACE14B_S0', 0, 1), 'hi<0'),
         ('C4', 'F3 method - (F3 real-frame read-out + .03) <= 0, +0 (point estimate, old main-rule limit)', 'rate', ('METHOD', 'REAL', 0, 1), 'pt<=.03'),
         ('D1', "state 'fell' d' method - naive sample 0, +0, CI above 0", 'rate', ('FELL_M', 'FELL_N', 0, 2), 'lo>0'),
         ('E1', "EXPECTATION: d' frozen video - d' method, +2 (pass = CI above 0)", 'rate', ('FROZEN_VIDEO', 'METHOD', 2, 2), 'lo>0'),
         ('E2', 'EXPECTATION: coverage@1 state rule gate - method, +0 (pass = CI above 0)', 'cov', ('SCOV1_RG', 'SCOV1_SM', 0), 'lo>0'),
         ('E3', 'EXPECTATION: coverage@1 state rule gate - method, +2 (pass = CI above 0)', 'cov', ('SCOV1_RG', 'SCOV1_SM', 2), 'lo>0'),
         ('E4', 'EXPECTATION: coverage@1 state rule gate same filter as ours (A0) - method, +0 (pass = CI above 0)', 'cov', ('SCOV1_RGA0', 'SCOV1_SM', 0), 'lo>0'),
         ('E5', 'EXPECTATION: coverage@1 state rule gate same filter as ours (A0) - method, +2 (pass = CI above 0)', 'cov', ('SCOV1_RGA0', 'SCOV1_SM', 2), 'lo>0')]
    rng = np.random.default_rng(80)
    subs = np.stack([rng.choice(126, 80, replace=False) for _ in range(nsub)])
    bidx = np.random.default_rng(0).integers(0, 80, size=(nb, 80))
    out = []
    for cid, txt, kind, args, rule in C:
        a, b, k = args[0], args[1], args[2]
        pts, los, his = np.zeros(nsub), np.zeros(nsub), np.zeros(nsub)
        A_, B_ = D[(a, k)], D[(b, k)]
        for i, sb in enumerate(subs):
            if kind == 'rate':
                j = args[3]
                Xa, Xb = A_[sb], B_[sb]
                pa, pb = agg(Xa)[j], agg(Xb)[j]
                ba, bb = agg_last(Xa[bidx])[:, j], agg_last(Xb[bidx])[:, j]
            else:
                va, vb = A_[sb], B_[sb]
                pa, pb = va.mean(), vb.mean(); ba, bb = va[bidx].mean(1), vb[bidx].mean(1)
            dv = ba - bb
            pts[i] = pa - pb; los[i], his[i] = np.nanpercentile(dv, 2.5), np.nanpercentile(dv, 97.5)
        if rule == 'lo>0':
            ok = los > 0
        elif rule == 'hi<0':
            ok = his < 0
        elif rule == 'pt>=.30&lo>0':
            ok = (pts >= .30) & (los > 0)
        else:   # C4: F3 method - F3 real <= .03
            ok = pts <= .03
        full = None
        if kind == 'rate':
            full = agg(D[(a, k)])[args[3]] - agg(D[(b, k)])[args[3]]
        else:
            full = D[(a, k)].mean() - D[(b, k)].mean()
        out.append(dict(condition=cid, text=txt, point='+%d' % k, pass_share='%.4f' % ok.mean(), median_stat='%.4f' % np.median(pts),
                        stat_q05='%.4f' % np.percentile(pts, 5), stat_q95='%.4f' % np.percentile(pts, 95),
                        median_ci_lo='%.4f' % np.median(los), median_ci_hi='%.4f' % np.median(his), dev126_stat='%.4f' % full,
                        n_subsets=nsub, subset_size=80, boot=nb))
        print('power %s pass %.3f median %.4f (%.0fs)' % (cid, ok.mean(), np.median(pts), time.time() - t0), flush=True)
    with wopen(F_PW, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
    print('wrote', F_PW)
    log(dict(step='power', n_subsets=nsub, subset_size=80, boot=nb, rng_subsets=80, rng_boot=0,
             pass_shares={r['condition']: r['pass_share'] for r in out}))
    return out


# ------------------------------------------------------------------------------------------------ rule gate on the method's own filter (C58)
RG_A0 = DATA + '/sys/belief2/RULEGATE_A0'


def build_rulegate_a0():
    """decision C58: RULEGATE (code/sys_rulegate.py build(), unchanged rule: Twin-in-the-Loop movement test 2 cm / 5 deg on the
    heaviest member, seen-moving objects moved, K = 4 by the SYS min-mismatch draw) applied to the method's own filter A0
    (sys/belief3/features_A0_p{k}.json, prep_item(..., 'A0')) instead of A0FIX. No threshold tuned. New files only."""
    import egb as E
    import cmr as C
    import sys_belief as SB
    import sys_rulegate as RG
    for point in (0, 2, 8):
        out = RG_A0 + '/p%d' % point
        if os.path.exists(out + '/_log.json'):
            print('RULEGATE_A0 +%d exists, kept' % point); continue
        os.makedirs(out, exist_ok=True)
        rows = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % point))['rows']
        its = E.items_for(point)
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
        split = {(o['scene'], o['object']): o['split'] for o in P if o['method'] == 'FROZEN'}
        log_ = {}
        for sc in sorted({r['scene'] for r in rows}):
            rs = [r for r in rows if r['scene'] == sc]
            it = its[sc]; g = dict(np.load(it['seen']))
            d0 = C.prep_item(it, rs, 'A0')
            w = d0['w']; mstar = int(np.argmax(w))
            dvec = []
            for r in rs:
                k = r['col']
                if split[(sc, r['object'])] == 'visible':
                    dvec.append(1); continue
                pl, ql = E.last_valid(g, k)
                if pl is None:
                    dvec.append(0); continue
                dp_ = float(np.linalg.norm(d0['P'][mstar, k] - pl)); da = float(RG.qangle(d0['Q'][mstar, k], ql))
                dvec.append(int(dp_ >= RG.MOVE_M or da >= RG.MOVE_DEG))
            dvec = np.array(dvec)
            M = d0['A'][:E.N, :len(rs)] > 0.5
            mis = (M != dvec[None].astype(bool)).sum(1)
            mn = int(mis.min()); at = np.where(mis == mn)[0]
            idx = at[SB.sys4(w[at], SB.SEED, d0['item'])]
            np.savez(out + '/%s_K4.npz' % d0['item'], position=d0['P'][idx], quaternion=d0['Q'][idx], member_index=idx, min_mismatch=mn,
                     n_at_min=len(at), d=dvec, mstar=mstar, objects=np.array([r['object'] for r in rs]), weight=np.full(SB.K4, 1.0 / SB.K4))
            log_[d0['item']] = dict(scene=sc, mstar=mstar, d=dvec.tolist(), min_mismatch=mn, n_at_min=int(len(at)), members=idx.tolist())
        json.dump(dict(point=point, rule='methods/rulegate.md applied to filter A0 (decision C58); code/results_r123.py rulegate_a0',
                       items=log_), wopen(out + '/_log.json', 'w'), indent=0)
        print('RULEGATE_A0 +%d: %d recordings, d share %.3f' % (point, len(log_), np.mean([v for x in log_.values() for v in x['d']])), flush=True)
    log(dict(step='rulegate_a0', rule='C58: RULEGATE movement test on filter A0', out='sys/belief2/RULEGATE_A0'))

# ------------------------------------------------------------------------------------------------ plain page
def f2(x, n=2):
    return ('%.' + str(n) + 'f') % float(x) if x not in ('', None) else 'n/a'


def run_plain():
    """plain-words page (V24 list (a)-(i) applied): 'moved' = moved outcome (> 2 cm or tilt > 45 deg); 'fell' only for tilt > 45 deg"""
    R1 = {(r['point'], r['group'], r['row']): r for r in csv.DictReader(open(F_R1))}
    R2 = list(csv.DictReader(open(F_R2)))
    R3 = {(r['point'], r['row']): r for r in csv.DictReader(open(F_R3))}
    A = audit()
    FR = {r['row']: r for r in csv.DictReader(open(F_FR))} if os.path.exists(F_FR) else {r['row']: r for r in run_frames()}
    RV = {}
    f_rv = TIN + '/rv2_audit_shares.csv'
    if os.path.exists(f_rv):
        for r in csv.DictReader([l for l in open(f_rv).read().splitlines() if l and not l.startswith('#')]):
            RV[(r['row'], r['label'])] = r['share']
    fut = {}
    for l in open(T + '/sys_futures.csv'):
        c = l.strip().split(',')
        if len(c) == 4 and c[1] == 'SYS-M' and c[2] == 'fewer_than_4_distinct_moved_vectors_recordings':
            fut[c[0]] = int(c[3])

    def cov(pt, row, K, level=None):
        for r in R2:
            if r['point'] == pt and r['row'] == row and str(r['K']) == str(K) and r['coverage'] and (level is None or r['level'].startswith(level)):
                return r
        return None

    def pc(x):
        return '%d %%' % round(100 * float(x)) if x not in ('', None) else 'n/a'

    def rg(r, lo, hi):
        return '%s to %s' % (pc(r[lo]), pc(r[hi]))

    def au(row, truth, label):
        return aud(A, row, 0, truth, label)[0]
    m0, m2 = R1[('+0', 'ALL126', 'METHOD')], R1[('+2', 'ALL126', 'METHOD')]
    b0, f2r = R1[('+0', 'ALL126', 'BASE')], R1[('+2', 'ALL126', 'FROZEN_VIDEO')]
    v0 = R1[('+0', 'ALL126', 'VACE14B')]
    fe = {(p, n): R1[(p, 'STATE_FELL', n)] for p in ('+0', '+2') for n in ('METHOD_STATE_FELL', 'NAIVE_STATE_FELL', 'RULEGATE_A0_FELL')}
    c0, c2 = cov('+0', 'SYS-M', 4), cov('+2', 'SYS-M', 4)
    mp0, mp2 = cov('+0', 'METHOD', 4, 'picture'), cov('+2', 'METHOD', 4, 'picture')
    bp0, bp2 = cov('+0', 'BASE', 4, 'picture'), cov('+2', 'BASE', 4, 'picture')
    np0 = cov('+0', 'NAIVE', 4, 'picture')
    u0, re0 = cov('+0', 'UPPER_BOUND', 1000), cov('+0', 'REAL', 1)
    k1 = {(p, n): cov(p, n, 1) for p in ('+0', '+2') for n in ('SYS-M', 'NAIVE_STATE', 'RULEGATE_A0')}
    r3m, r3n, r3p = R3[('+0', 'METHOD')], R3.get(('+0', 'NAIVE')), R3.get(('+0', 'P1'))
    r3b, r3f = R3[('+0', 'BASE')], R3[('+0', 'FROZEN_VIDEO')]
    r3l = R3.get(('+0', 'LTXV4')) or R3.get(('+0', 'LTXV')); r3l2 = R3.get(('+2', 'LTXV4')) or R3.get(('+2', 'LTXV')); r3c = R3.get(('+0', 'COGVX5BI2V'))
    lt_name = 'LTX-Video with %s seeds' % ('4' if ('+0', 'LTXV4') in R3 else '2')
    L = ['# Results in plain words (development set: 126 recordings; exploratory)', '',
         'Setting: a camera watches a ball roll toward standing pins, looks away, and looks back. The system must say what the table '
         'looks like when the camera returns. A pin counts as "moved" if it shifted more than 2 cm or tipped more than 45 degrees; it '
         '"fell" only if it tipped more than 45 degrees. "Short look": the camera turned away at once; "longer look": it saw a little '
         'more first. Ranges are 95 % ranges from resampling recordings.', '',
         '## 1. It knows which objects move', '',
         'Our method draws the returned picture from a physics guess of which pins moved, and an automatic reading of its pictures '
         'picks out the moved pins far better than a video model that only continues the video.', '',
         '- %s of the pins that really moved are shown moved in our picture by the automatic reading (short look; range %s; base video '
         'model %s). An AI agent that was not shown the truth saw %s of the truly moved pins shown displaced or lying (23 recordings; the '
         'automatic reading says %s on the same clips).' % (pc(m0['H3']), rg(m0, 'H3_lo', 'H3_hi'), pc(b0['H3']),
                                                          pc(au('METHOD', 'moved', 'MOVED')), pc(au('METHOD', 'moved', 'v4_H3'))),
         '- %s of the pins that really stayed are shown moved (range %s): the price of the hits.' % (pc(m0['F3']), rg(m0, 'F3_lo', 'F3_hi')),
         '- Separation of moved from standing pins, on a scale where 0 is guessing: %s for our method, %s for the base video model '
         '(short look).' % (f2(m0['dprime']), f2(b0['dprime'])), '',
         'Where the method loses: at the longer look, frozen memory (holding the last picture seen) separates better (%s against our %s), '
         'because part of the motion is already in view. At the short look, prompt-pushed video and the 14-billion-parameter video model '
         'show more moved pins as moved (%s and %s against our %s), but they do the same to most standing pins (%s and %s; prompt-pushed '
         'video mostly by erasing them). The AI agent that judged our pictures without the truth also saw %s of the standing pins as moved; '
         'for the 14-billion-parameter video model a second AI agent saw more truly moved pins shown moved (%s against our %s), and %s '
         'of its resting pins moved.' % (
             f2(f2r['dprime']), f2(m2['dprime']), pc(R1[('+0', 'ALL126', 'P1')]['H3']), pc(v0['H3']), pc(m0['H3']),
             pc(R1[('+0', 'ALL126', 'P1')]['F3']), pc(v0['F3']),
             pc(au('METHOD', 'stayed', 'MOVED')), pc(au('VACE14B', 'moved', 'MOVED')), pc(au('METHOD', 'moved', 'MOVED')),
             pc(au('VACE14B', 'stayed', 'MOVED'))), '',
         'Limit: "moved" includes a pin that slides or leans while still standing. %s of the pins our method moves end that way (drawn '
         'standing a little away), against %s of the pins that really moved (short look; recomputed from the stored states). Counting only '
         'pins that FELL, the imagined states separate fallen from standing pins at %s at the short look and %s at the longer look; '
         'naive physics: %s and %s; a rule gate with a fixed threshold on the same filter as ours: %s and %s.' % (
             pc(R1[('+0', 'LIMIT', 'LIMIT_METHOD_MOVED_NOT_FELL')]['H3']), pc(R1[('+0', 'LIMIT', 'LIMIT_REAL_MOVED_NOT_FELL')]['H3']),
             f2(fe[('+0', 'METHOD_STATE_FELL')]['dprime']), f2(fe[('+2', 'METHOD_STATE_FELL')]['dprime']),
             f2(fe[('+0', 'NAIVE_STATE_FELL')]['dprime']), f2(fe[('+2', 'NAIVE_STATE_FELL')]['dprime']),
             f2(fe[('+0', 'RULEGATE_A0_FELL')]['dprime']), f2(fe[('+2', 'RULEGATE_A0_FELL')]['dprime'])), '',
         '## 2. One of its futures is the real one', '',
         'Our method proposes up to four futures (fewer than four different ones in %s recordings at the short look and %s at the longer '
         'look); a recording counts as covered when one of them gets every pin right (moved or stayed).' % (fut.get('0', 'n/a'), fut.get('2', 'n/a')), '',
         '- Judged from the pictures by the same automatic reading, our four futures cover %s of recordings at the short look and %s at '
         'the longer look; the base video model with four samples covers %s and %s.' % (pc(mp0['coverage']), pc(mp2['coverage']),
                                                                                       pc(bp0['coverage']), pc(bp2['coverage'])),
         '- Judged on the imagined states themselves (before any picture), the four futures cover %s and %s; four naive physics guesses '
         'through the same pictures cover %s at the short look.' % (pc(c0['coverage']), pc(c2['coverage']), pc(np0['coverage'])),
         '- The physics simulation holds a right future in %s of recordings: the ceiling for choosing among its futures.' % pc(u0['coverage']), '',
         'Where the method loses: with ONE future, the fixed-threshold rule gate on the same filter equals our method at the short look '
         '(%s; %s at the longer look) and naive physics (%s and %s) is at or above it (ours %s and %s; imagined states; the differences '
         'are within chance); at the longer look our gate adds no detectable coverage with four futures over choosing futures by '
         'physics weight alone; and reading even the real return picture gets every pin right in only %s of recordings.' % (
             pc(k1[('+0', 'RULEGATE_A0')]['coverage']), pc(k1[('+2', 'RULEGATE_A0')]['coverage']), pc(k1[('+0', 'NAIVE_STATE')]['coverage']),
             pc(k1[('+2', 'NAIVE_STATE')]['coverage']), pc(k1[('+0', 'SYS-M')]['coverage']), pc(k1[('+2', 'SYS-M')]['coverage']), pc(re0['coverage'])), '',
         '## 3. It looks real and stays honest where nothing happens', '',
         'Where the imagined physics leaves a pin standing, our picture almost always shows it standing; the false alarms on standing pins '
         'come from the imagined physics moving them, not from the drawing.', '',
         '- Realism: an AI labeller that was not shown the truth judged %s of %s of our method\'s return frames a plausible photo (%s minor '
         'artefacts, %s broken); real frames: %s of %s; the 14-billion-parameter video model: %s of %s; prompt-pushed video: %s of %s '
         '(%s broken). 23 recordings of one fold, shortest look, one labeller per row (two AI labellers; ours and the base model by the '
         'same one: base model %s of %s).' % (
             FR['T0_SYS']['plausible'], FR['T0_SYS']['n_clips'], FR['T0_SYS']['minor'], FR['T0_SYS']['broken'],
             FR['REAL']['plausible'], FR['REAL']['n_clips'], FR['VACE14B']['plausible'], FR['VACE14B']['n_clips'],
             FR['P1']['plausible'], FR['P1']['n_clips'], FR['P1']['broken'], FR['BASE']['plausible'], FR['BASE']['n_clips']),
         '- The renderer on its own (drawing the TRUE states): %s of 23 frames a plausible photo, %s with minor artefacts, %s broken '
         '(same kind of judgement, fold 0, short look).' % (
             RV.get(('T0_GT', 'frame_plausible_photo'), 'n/a').split('.')[0], RV.get(('T0_GT', 'frame_minor_artefacts'), 'n/a').split('.')[0],
             RV.get(('T0_GT', 'frame_broken'), 'n/a').split('.')[0]),
         '- %s of standing pins are shown moved by our method; naive physics through the same drawing: %s.' % (
             pc(r3m['F3']), pc(r3n['F3']) if r3n else 'n/a'),
         '- %s of standing pins look erased or altered in our pictures, nearly all of them pins the imagined physics moved; prompt-pushed '
         'video: %s.' % (pc(r3m['gone_altered_on_stayed']), pc(r3p['gone_altered_on_stayed']) if r3p else 'n/a'), '',
         'Where the method loses: the base video model (%s), frozen memory (%s), %s (%s at the short look, %s at the longer look) and '
         'CogVideoX (%s, on 63 recordings) show fewer standing pins as moved than our method (%s and %s), because they move almost '
         'nothing; and at the longer look frozen memory separates moved from standing pins better than our method (%s against %s).' % (
             pc(r3b['F3']), pc(r3f['F3']), lt_name, pc(r3l['F3']) if r3l else 'n/a', pc(r3l2['F3']) if r3l2 else 'n/a',
             pc(r3c['F3']) if r3c else 'n/a', pc(r3m['F3']), pc(R3[('+2', 'METHOD')]['F3']), f2(f2r['dprime']), f2(m2['dprime'])), '']
    # ---- result cards (owner's rule: one sentence, one picture, at most three numbers with meanings, one "where it loses" line)
    lt0 = R3.get(('+0', 'LTXV4')) or R3.get(('+0', 'LTXV'))
    cards = [
        dict(result='R1', sentence='It knows which pins move.', figure='figures/fig_r1_plane.png',
             numbers=[(pc(m0['H3']), 'of the pins that really moved, our picture shows this share as moved (automatic reading, shortest look, 126 '
                                     'recordings); the base video model: %s' % pc(b0['H3'])),
                      (pc(au('METHOD', 'moved', 'MOVED')), 'of the truly moved pins were seen moved in our pictures, and %s in the base model\'s '
                                                         '(an AI agent that was not shown the truth; 23 of the 126 recordings)' % pc(au('BASE', 'moved', 'MOVED'))),
                      (pc(m0['F3']), 'of the pins that stayed are shown moved (base model: %s)' % pc(b0['F3']))],
             loses='A little later in the roll, simply holding the last picture seen separates moved from standing pins better than we do.'),
        dict(result='R2', sentence='One of its futures is the real one in about 1 recording in 3.', figure='figures/fig_r2_coverage.png',
             numbers=[(pc(mp0['coverage']), 'of recordings covered by our four futures (every pin right, read from the pictures, shortest look)'),
                      (pc(bp0['coverage']), 'for the base video model with four samples, read the same way'),
                      (pc(u0['coverage']), 'the physics holds a right future at all; %s: the most any picture can score, since reading even the real '
                                       'picture gets every pin right only that often' % pc(re0['coverage']))],
             loses='With one future only, plain physics does as well as we do, and so does a fixed-threshold rule at the shortest look '
                   '(about 1 recording in 10; imagined states).'),
        dict(result='R3', sentence='Its pictures look like photos, and it disturbs resting pins less than plain physics.', figure='figures/fig_r3_real_honest.png',
             numbers=[('%s of %s' % (FR['T0_SYS']['plausible'], FR['T0_SYS']['n_clips']),
                       'of our return frames judged a plausible photo by an AI agent that was not shown the truth, %s broken (prompt-pushed video, judged by a second AI agent: '
                       '%s of %s broken)' % ('none' if str(FR['T0_SYS']['broken']) == '0' else FR['T0_SYS']['broken'], FR['P1']['broken'], FR['P1']['n_clips'])),
                      (pc(r3m['F3']), 'of resting pins shown moved by us, against %s for plain physics through the same drawing' % (pc(r3n['F3']) if r3n else 'n/a')),
                      (pc(R1[('+0', 'LIMIT', 'LIMIT_METHOD_MOVED_NOT_FELL')]['H3']), 'of the pins we move only slide or lean and stay standing, '
                       'against %s in reality' % pc(R1[('+0', 'LIMIT', 'LIMIT_REAL_MOVED_NOT_FELL')]['H3']))],
             loses='Video models that move almost nothing (base model, LTX-Video, CogVideoX, frozen memory) disturb fewer resting pins than '
                   'we do, and %s of resting pins look erased or altered in our pictures.' % pc(r3m['gone_altered_on_stayed']))]
    # the loses-lines carry no numbers; the facts behind them are asserted here from the tables
    assert float(f2r['dprime']) > float(m2['dprime'])
    assert all(float(k1[(p_, n_)]['coverage']) >= float(k1[(p_, 'SYS-M')]['coverage']) - 1e-9 for p_, n_ in (('+0', 'RULEGATE_A0'), ('+0', 'NAIVE_STATE'), ('+2', 'NAIVE_STATE')))
    assert all(float(x['F3']) < float(r3m['F3']) for x in (r3b, r3f, lt0, r3c) if x)
    for c in cards:
        c['figure_exists'] = os.path.exists(EXPORT + '/' + c['figure'])
    head = ['# Results in brief (development set: 126 recordings; exploratory)', '']
    for c in cards:
        head += ['## %s' % c['sentence'], '', '![](%s)' % c['figure'], ''] + ['- **%s** %s' % (n, m) for n, m in c['numbers']] + \
                ['', 'Where it loses: ' + c['loses'], '']
    wopen(T + '/R123_cards.md', 'w').write('\n'.join(head))
    json.dump(dict(set='development, 126 recordings, exploratory', source='code/results_r123.py (numbers pulled from tables/R1-R3, '
                   'blind_audit_shares.csv, blind_frame_classes.csv)',
                   cards=[dict(c, numbers=[dict(number=n, meaning=m) for n, m in c['numbers']]) for c in cards]),
              wopen(T + '/R123_cards.json', 'w'), indent=1)
    L = head + ['---', '', '# Details', ''] + L[1:]
    wopen(F_PL, 'w').write('\n'.join(L))
    print('wrote', F_PL)


# ------------------------------------------------------------------------------------------------ read (v4 on clips / pictures not yet read)
def cv_paths(row, k, s):
    ss = s.replace('/', '__')
    c = [OO + '/jobs/run_sys/cv750_f%d/clips_CV750_%s/p%d/%s/sample0_seed0' % (f, row, k, ss) for f in range(5)]
    if row == 'GT':   # fold 0 has no clips_CV750_GT: the step-750 pilot clips of fold 0 are the same renderer and states (meta checked)
        c.append(OO + '/jobs/run_sys/f0/clips_PILOT750/p%d/%s/sample0_seed0' % (k, ss))
    for d in c:
        if os.path.exists(d + '/FINISHED'):
            m = json.load(open(d + '/meta.json'))
            assert m['lora'].endswith('/adapter/step00750') and m['sample'] == 0 and m['point'] == k, d
            return [('0', d + '/readout_frame.png', m['state_root'])]
    return []


READS = [('BASE_S3', (0, 2), 'SR:BASE:3'), ('CV750_SYS', (0, 2), 'CV:SYS'), ('CV750_NAIVE', (0, 2), 'CV:NAIVE'),
         ('CV750_GT', (0, 2), 'CV:GT'), ('P1_S1', (0, 2), 'SR:B2S1:P1:1'), ('P2_S1', (0, 2), 'SR:B2S1:P2:1'),
         ('P3_S1', (0, 2), 'SR:B2S1:P3:1'), ('VACE14B', (2,), 'SR:B3:VACE14B:0'), ('SYSM_F', (0, 2), 'SYSM'),
         ('SYSM_FA', (0, 2), 'SYSMA'), ('T0_SYS_S0', (8,), 'T0S0:SYS_A0'), ('T0_NAIVE_S0', (8,), 'T0S0:NAIVE'), ('LTXV', (0, 2), 'SR:B3:LTXV:0+1'),
         ('COSMOS2B', (0, 2), 'SR:B3:COSMOS2B:0+1'), ('LTXV_S23', (0, 2), 'SR:B3:LTXV:2+3'), ('LTXV_P2B', (2,), 'SR:B3:LTXV:0+1')]


def run_read(only, refresh):
    import s3_read4 as SR
    from pathlib import Path
    from PIL import Image
    import readout4 as R4
    from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm
    assert hashlib.sha256(open(OO + '/code/readout4.py', 'rb').read()).hexdigest() == SHA
    os.makedirs(OUTD, exist_ok=True)
    rr = json.load(open(OO + '/T3/readout_real.json'))
    for k in (0, 2, 8):
        todo = []
        for n, pts, spec in READS:
            dest = '%s/%s_p%d.json' % (OUTD, n, k)
            if k not in pts or (only and n not in only) or (os.path.exists(dest) and not refresh):
                continue
            todo.append((n, spec, dest))
        if not todo:
            continue

        def units(spec, sc, fr):
            ss = sc.replace('/', '__')
            if spec.startswith('SR:'):
                return [(a, str(b), '') for a, b in SR.samples(spec[3:], k, sc, fr, True)]
            if spec.startswith('CV:'):
                return cv_paths(spec[3:], k, sc)
            if spec == 'SYSM':
                ps = [(str(i), OO + '/sys/t0/SYSM/p%d/s%d/%s/%s/%05d.png' % (k, i, ss, fr['camera'], int(fr['t_return'])), '') for i in (1, 2, 3)]
                return ps if all(os.path.exists(p[1]) for p in ps) else []
            if spec == 'SYSMA':   # recordings where some of futures 2-4 are absent (duplicates of an earlier future; sys/t0/SYSM/ABSENT.json)
                ab = json.load(open(OO + '/sys/t0/SYSM/ABSENT.json'))['absent'].get('p%d' % k, {})
                if sc not in ab:
                    return []
                ps = [(str(i), OO + '/sys/t0/SYSM/p%d/s%d/%s/%s/%05d.png' % (k, i, ss, fr['camera'], int(fr['t_return'])), '')
                      for i in (1, 2, 3) if (i + 1) not in ab[sc]]
                assert all(os.path.exists(p[1]) for p in ps), sc
                return ps
            if spec.startswith('T0S0:'):
                p = OO + '/sys/t0/%s/p%d/s0/%s/%s/%05d.png' % (spec[5:], k, ss, fr['camera'], int(fr['t_return']))
                return [('0', p, '')] if os.path.exists(p) else []
            raise ValueError(spec)
        Rr = {n: dict(per={}, num={}, K={}, real={}, realn={}, shift={}, rshift={}, clips=0, n_rec=0, seeds=set(), src=set()) for n, _, _ in todo}
        t0 = time.time()
        for i, sc in enumerate(sorted(rr['frames'])):
            fr = rr['frames'][sc]
            pins = sorted(int(x) for x in rr['pins'][sc]) if sc in rr['pins'] else []
            sds = {n: units(spec, sc, fr) for n, spec, _ in todo}
            if not pins or not any(sds.values()):
                continue
            seq = g.Seq(sc); Acam = sm.Cam(seq, fr['camera'], fr['t_turn']); Rf = sm.Cam(seq, fr['camera'], fr['t_return'])
            o_real, reg_real = R4.read4(Rf.rgb, Acam, pins)
            for n, sd in sds.items():
                if not sd:
                    continue
                X = Rr[n]; X['n_rec'] += 1; X['clips'] += len(sd); X['rshift'][sc] = reg_real['shift']
                reads, shs = [], []
                for sl, f, src in sd:
                    F = np.array(Image.open(f))[..., :3]
                    o, reg = R4.read4(F, Acam, pins); reads.append(o); shs.append(reg['shift']); X['seeds'].add(sl)
                    if src:
                        X['src'].add(src)
                X['shift'][sc] = shs; X.setdefault('labels', {})[sc] = [u[0] for u in sd]
                for p in pins:
                    v = [r[p] for r in reads if p in r]
                    if not v:
                        continue
                    key = '%s|%d' % (sc, p)
                    X['per'][key] = [x['cls'] for x in v]; X['num'][key] = [[x[q] for q in SR.NUM] for x in v]; X['K'][key] = len(v)
                    if p in o_real:
                        X['real'][key] = o_real[p]['cls']; X['realn'][key] = [o_real[p][q] for q in SR.NUM]
            if i % 10 == 0:
                print('read +%d %d/%d recordings %.0fs' % (k, i, len(rr['frames']), time.time() - t0), flush=True)
        for n, spec, dest in todo:
            X = Rr[n]
            if X['n_rec'] == 0:
                print('read', n, '+%d' % k, 'nothing to read (left pending)'); continue
            out = dict(row=n, point=k, readout='v4', thresholds=R4.THRESH, seeds=sorted(X['seeds']), numbers_fields=list(SR.NUM),
                       per_sample=X['per'], numbers=X['num'], K_per_pin=X['K'], real=X['real'], real_numbers=X['realn'], shift=X['shift'],
                       real_shift=X['rshift'], clips=X['clips'], recordings=X['n_rec'], source=spec, need_all_seeds=True,
                       state_roots=sorted(X['src']), labels=X.get('labels', {}), writer='code/results_r123.py read')
            with wopen(dest, 'w') as fh:
                json.dump(out, fh)
            cnt = {c: sum(v.count(c) for v in X['per'].values()) for c in ('STAYED', 'MOVED', 'GONE_ALTERED')}
            print('read', n, spec, '+%d' % k, 'recordings', X['n_rec'], 'clips', X['clips'], 'objects', len(X['per']), 'classes', cnt, '->', dest, flush=True)
            log(dict(step='read', row=n, point=k, spec=spec, recordings=X['n_rec'], clips=X['clips'], classes=cnt))


# ------------------------------------------------------------------------------------------------ main
def log(d):
    d = dict(time=time.strftime('%F %T'), method='RESULTS_R123 (card S4)', source='code/results_r123.py', exploratory=True, **d)
    with wopen(VLOG, 'a') as fh:
        fh.write(json.dumps(d) + '\n')


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else 'all'
    if POSTFIX:
        print('POST-FIX MODE (T8): inputs from %s, tables to %s' % (DATA, os.path.realpath(T)), flush=True)
        if cmd in ('rulegate_a0', 'read'):
            sys.exit('post-fix mode: `%s` is not run here (code/devfix_assemble.py built those files)' % cmd)
        if cmd in ('frames', 'all', 'plain'):   # T10 (C65c RULING 1): frames rewrites blind_frame_classes.csv; all and plain call it
            sys.exit('post-fix mode: `%s` is refused (C65c RULING 1); run golden, r1, r2, r3, ablations, power' % cmd)
    if cmd == 'rulegate_a0':
        build_rulegate_a0(); return
    if cmd == 'power':
        run_power(int(a[a.index('--n') + 1]) if '--n' in a else 2000); return
    if cmd == 'frames':
        run_frames(); return
    if cmd == 'read':
        only = set(a[a.index('--only') + 1].split(',')) if '--only' in a else None
        run_read(only, '--refresh' in a); return
    G = golden()
    with wopen(F_GO if cmd in ('golden', 'all') else os.devnull, 'w') as fh:
        fh.write('# golden checks of code/results_r123.py, %s\n' % time.strftime('%F %T') + '\n'.join(
            '%s,%s,%s' % ('pass' if ok else 'FAIL', n, d) for n, ok, d in G) + '\n')
    if not all(ok for _, ok, _ in G):
        sys.exit('golden check failed: no table written')
    if cmd == 'golden':
        return
    steps = {'r1': [run_r1], 'r2': [run_r2], 'r3': [run_r3], 'ablations': [run_ablations], 'plain': [run_plain],
             'all': [run_r1, run_r2, run_r3, run_ablations, run_frames, run_plain]}[cmd]
    for f in steps:
        f()
    S = {}
    if os.path.exists(F_R1):
        for r in csv.DictReader(open(F_R1)):
            if r['row'] == 'METHOD' and r['group'] == 'ALL126':
                S['R1_method_%s_H3_F3_d' % r['point']] = [r['H3'], r['F3'], r['dprime']]
    if os.path.exists(F_R2):
        for r in csv.DictReader(open(F_R2)):
            if r['row'] in ('SYS-M', 'METHOD') and r['coverage']:
                S['R2_%s_%s_K%s' % (r['row'], r['point'], r['K'])] = r['coverage']
    log(dict(step=cmd, golden_pass=sum(ok for _, ok, _ in G), golden_n=len(G),
             variants=['R1 method = SYS sample 0 picture only (C48), C44 used samples 0-2', 'R1 BASE / P rows on their verified seeds; '
                       'R2 uses every seed read (BASE 4, P 2)', 'R2 NAIVE state: first K of the 4 rendered draws; sys_futures.csv independent '
                       'draws printed beside', 'upper bound on scored set and on all objects'], **S))


if __name__ == '__main__':
    main()
