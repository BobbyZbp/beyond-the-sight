#!/usr/bin/env python3
"""Golden check of the oov2 HANDOFF copy (MASTER_PLAN addendum A2). Session B runs it after HANDOFF/signals/FULL_COPY_DONE exists,
on the copy (or on its own rsync of it), with any Python 3 that has numpy. It reads nothing outside --root and never opens TEST.
    python3 golden_check.py [--root /global/cfs/cdirs/m4999/rfr_oov2_handoff] [--skip-sha]
Checks (each prints PASS or FAIL; exit code 0 only if all pass):
  C1 manifest: every file in MANIFEST_FULL.tsv exists with its size and sha256 (--skip-sha: size only).
  C2 the 126-recording set: the set file has 126 TRAIN recordings; set hash 65b1b210d27fdd69 (as in decision.md).
  C3 G0a from the official curve (FINAL PROMPT B3): +8 survivors, pin means: real 0.031, A0 Brier 0.110 +- 0.001,
     FROZEN 0.031 +- 0.001, share of A0 p exactly 0 or 1 0.697 +- 0.002.
  C4 raw samples -> per-pin Brier: A0 moved Brier at +8 recomputed from the copied A0 forecasts and truth with the copied
     harness's outcome rule equals the curve file pin by pin (max |diff| < 1e-6).
  C5 raw samples -> energy score at +8 (pin end centroids, mean over the 126; J's values in oov2/tables/joint_scores.csv):
     A0 0.1643, A0FIX 0.1657, EGB-T_s0 0.1526, STACK_s0 0.1171 (each +- 0.0001).
  C6 video clips: FINISHED markers for 126 recordings x seeds 0-3 at +8, +0, +2 (clips/); gated clips (clips_gvid/) as in
     FULL_COPY_DONE; the +8 video row's survivor mean p 0.2529 (oov2/T2/scores/pins_p8.json).
"""
import argparse, hashlib, json, os, sys
import numpy as np

EXPECT_ES = {'A0': 0.1643, 'A0FIX': 0.1657, 'EGB-T_s0': 0.1526, 'STACK_s0': 0.1171}
OK = []


def report(name, ok, msg):
    OK.append(ok)
    print('%-4s %s  %s' % (name, 'PASS' if ok else 'FAIL', msg), flush=True)


def energy_score(X, w, y):
    w = w / w.sum()
    t1 = float(w @ np.linalg.norm(X - y, axis=1))
    u, inv = np.unique(X, axis=0, return_inverse=True)
    wu = np.bincount(inv.ravel(), weights=w, minlength=len(u))
    G = u @ u.T; n2 = np.diag(G)
    Dm = np.sqrt(np.maximum(n2[:, None] + n2[None, :] - 2 * G, 0))
    return t1 - 0.5 * float(wu @ Dm @ wu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--skip-sha', action='store_true')
    a = ap.parse_args()
    R = a.root.rstrip('/')
    if os.path.basename(R) == 'code':                      # run from oov2/code inside the copy
        R = os.path.dirname(os.path.dirname(R))
    O, D = R + '/oov2', R + '/deps'
    RC = D + '/stage0_v3/ROLEFIX_CANDIDATE'
    sys.path.insert(0, D + '/code/rfr-v2-stage0')
    from v3 import harness as H                            # copied harness; imports numpy and the standard library only

    # C1 manifest
    man = R + '/MANIFEST_FULL.tsv'
    if not os.path.exists(man):
        report('C1', False, 'MANIFEST_FULL.tsv missing (FULL_COPY_DONE not written yet?)')
    else:
        bad, n, nbytes = [], 0, 0
        for line in open(man):
            if line.startswith('#') or line.startswith('path\t'):
                continue
            rel, size, sha = line.rstrip('\n').split('\t')[:3]
            f = R + '/' + rel; n += 1; nbytes += int(size)
            if not os.path.isfile(f) or os.path.getsize(f) != int(size):
                bad.append(rel); continue
            if not a.skip_sha:
                h = hashlib.sha256()
                with open(f, 'rb') as fh:
                    for b in iter(lambda: fh.read(1 << 20), b''):
                        h.update(b)
                if h.hexdigest() != sha:
                    bad.append(rel)
        report('C1', not bad, '%d files, %.2f GB, %s%s' % (n, nbytes / 1e9, 'size only' if a.skip_sha else 'size + sha256',
                                                       '' if not bad else '; mismatched: %d, first %s' % (len(bad), bad[:3])))

    # C2 set
    cset = json.load(open(RC + '/curve_set_candidate.json'))['sequences']
    hs = hashlib.sha256('\n'.join(sorted(cset)).encode()).hexdigest()[:16]
    report('C2', len(cset) == 126 and all('/train/' in s for s in cset) and hs == '65b1b210d27fdd69',
           '%d recordings, all TRAIN: %s, set hash %s' % (len(cset), all('/train/' in s for s in cset), hs))

    # C3 G0a from the curve
    C = json.load(open(D + '/stage0_v3/CURVE_CORRECTED/curve_corrected_p8.json'))['pins']
    sv = lambda m: [o for o in C if o['method'] == m and o['split'] == 'undecided' and o['scene'] in cset]
    a0, fr = sv('A0'), sv('FROZEN')
    real = np.mean([o['outcome'] for o in a0]); ba0 = np.mean([o['brier'] for o in a0]); bfr = np.mean([o['brier'] for o in fr])
    p = np.array([1 - np.sqrt(o['brier']) if o['outcome'] == 1 else np.sqrt(o['brier']) for o in a0])
    share01 = float(np.mean((p < 1e-9) | (p > 1 - 1e-9)))
    report('C3', abs(real - 0.031) <= 0.0006 and abs(ba0 - 0.110) <= 0.001 and abs(bfr - 0.031) <= 0.001 and abs(share01 - 0.697) <= 0.002,
           '+8 survivors (%d pins): real %.4f, A0 Brier %.4f, FROZEN %.4f, A0 0/1 share %.4f' % (len(a0), real, ba0, bfr, share01))

    # items at +8 (as score.py runs_items)
    its = {}
    for i in range(16):
        run = RC + '/run_p8_piece%02d' % i
        for it in json.load(open(run + '/seen/index.json'))['items']:
            if it['L'] == 11 and it['scene'] in cset:
                its[it['scene']] = dict(item=it['item'], sealed=run + '/sealed/' + it['scene'].replace('/', '__') + '.npz',
                                        A0=run + '/forecasts/A0/' + it['item'] + '.npz')
    assert set(its) == set(cset)

    # C4 + C5 raw samples
    curve = {(o['scene'], int(o['object'])): o['brier'] for o in C if o['method'] == 'A0'}
    rows = {'A0': None, 'A0FIX': O + '/T1/rows/A0FIX/p8', 'EGB-T_s0': O + '/T2/egb/EGB-T_s0/p8', 'STACK_s0': O + '/T2/stack/STACK_s0/p8'}
    es = {r: [] for r in rows}
    dmax, npins = 0.0, 0
    for s in sorted(its):
        it = its[s]; t = dict(np.load(it['sealed']))
        ks = [k for k in range(len(t['role'])) if t['role'][k] == 2 and t['turn_valid'][k] and t['return_valid'][k]]
        y = t['return_position'][ks].reshape(-1)
        for r, d in rows.items():
            f = np.load(it['A0'] if d is None else d + '/' + it['item'] + '.npz')
            P, Q, w = np.asarray(f['position'], float), np.asarray(f['quaternion'], float), np.asarray(f['weight'], float)
            es[r].append(energy_score(P[:, ks].reshape(len(w), -1), w, y))
            if r == 'A0':
                w = w / w.sum()
                for k in ks:
                    key = (s, int(t['object_ids'][k]))
                    if key not in curve:
                        continue
                    m = H.outcome(t['turn_position'][k][None], t['turn_quaternion'][k][None], P[:, k], Q[:, k])[0]
                    yt = H.outcome(t['turn_position'][k][None], t['turn_quaternion'][k][None], t['return_position'][k][None],
                                   t['return_quaternion'][k][None])[0][0]
                    dmax = max(dmax, abs((float(w @ m) - yt) ** 2 - curve[key])); npins += 1
    report('C4', npins >= 1000 and dmax < 1e-6, 'A0 moved Brier at +8 recomputed on %d pins; max |diff| vs curve %.2e' % (npins, dmax))
    got = {r: float(np.mean(v)) for r, v in es.items()}
    report('C5', all(abs(got[r] - EXPECT_ES[r]) <= 1e-4 for r in rows),
           'energy score at +8: ' + ', '.join('%s %.4f (J %.4f)' % (r, got[r], EXPECT_ES[r]) for r in rows))

    # C6 clips and the video row
    def nfin(base, point, seeds):
        b = base + '/p%d' % point
        if not os.path.isdir(b):
            return 0
        return sum(all(os.path.exists('%s/%s/seed%d/FINISHED' % (b, sc, sd)) for sd in seeds) for sc in os.listdir(b))
    V = O + '/jobs/run_video'
    n = {p: nfin(V + '/clips', p, range(4)) for p in (8, 0, 2)}
    g = {p: nfin(V + '/clips_gvid', p, range(2)) for p in (8, 0)}
    exp_g = None
    sig = R + '/signals/FULL_COPY_DONE'
    if os.path.exists(sig):
        for line in open(sig):
            if line.startswith('gated_recordings_complete'):
                exp_g = json.loads(line.split('=', 1)[1])
    pins = json.load(open(O + '/T2/scores/pins_p8.json'))['pins']
    vs = [o['p'] for o in pins if o['method'] == 'VIDEO' and o['split'] == 'undecided']
    ok = all(v == 126 for v in n.values()) and abs(np.mean(vs) - 0.2529) < 1e-4 and (exp_g is None or {str(k): v for k, v in g.items()} == exp_g)
    report('C6', ok, 'plain clips, recordings with seeds 0-3 finished: %s; gated (seeds 0-1): %s (expected %s); +8 video survivor mean p %.4f'
           % (n, g, exp_g, np.mean(vs)))
    print('ALL PASS' if all(OK) else 'SOME CHECKS FAILED')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
