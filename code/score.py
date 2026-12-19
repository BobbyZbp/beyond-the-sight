"""Scorer for oov2 (FINAL PROMPT B2 "Scores", B4 guards, B5 rules). CPU only.

    python score.py pins            # per-pin rows of every available row at +0, +2, +8 -> T2/scores/pins_p<k>.json
    python score.py joint [--quick] # energy score + outside-rate per recording -> T2/scores/joint_p<k>.json
    python score.py decide          # stats, paired differences, F2 / M decisions -> tables/*.csv, logs/decisions.json

Rows: from the official curve file (FROZEN, CLIM, CLIMRANK, B2, A0, ORACLE, STEPB2M; harness v3.curve, unchanged);
EGB-T_s{0,1,2}, EGB-L_s{0,1,2} (oov2/T2/egb, scored here by harness.score_item on the sealed truth of the curve run);
T-PLATT, L-PLATT (cross-fitted Platt of A0 / STEPB2M, from egb features); VIDEO-K and T1 rows when their files exist.
Statistics: per-recording mean of pin Brier; paired bootstrap over recordings, harness.boot (10,000, default_rng(0)).
"""
import json, os, sys, zlib, hashlib, glob
import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
CC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/CURVE_CORRECTED/curve_corrected_p%d.json'
RC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE'
SC = OO + '/T2/scores'
os.makedirs(SC, exist_ok=True)
LOOK = {0: 3, 2: 5, 8: 11}
POINTS = (0, 2, 8)
SEEDS = (0, 1, 2)


def set_hash(scenes):
    return hashlib.sha256('\n'.join(sorted(scenes)).encode()).hexdigest()[:16]


def runs_items(point):
    cset = json.load(open(RC + '/curve_set_candidate.json'))['sequences']
    out = {}
    for i in range(16):
        run = RC + '/run_p%d_piece%02d' % (point, i)
        for it in json.load(open(run + '/seen/index.json'))['items']:
            if it['L'] == LOOK[point] and it['scene'] in cset:
                assert '/train/' in it['scene']
                out[it['scene']] = dict(item=it['item'], run=run, sealed=run + '/sealed/' + it['scene'].replace('/', '__') + '.npz',
                                        A0=run + '/forecasts/A0/' + it['item'] + '.npz',
                                        STEPB2M=RC + '/run_p%d_modelb/forecasts/STEPB2M/%s.npz' % (point, it['item']))
    assert set(out) == set(cset)
    return out


def check01(pins):
    for o in pins:
        for k in ('brier', 'brier_fell'):
            if o.get(k) is not None:
                assert -1e-9 <= o[k] <= 1 + 1e-9, ('B4 guard: Brier outside [0,1]', o)


def extra_sample_rows(point):
    """name -> folder with <item>.npz in harness format"""
    rows = {}
    for tag in ('EGB-T', 'EGB-L', 'EGB-F'):
        for s in SEEDS:
            d = OO + '/T2/egb/%s_s%d/p%d' % (tag, s, point)
            if os.path.exists(d + '/_egb_log.json'):
                rows['%s_s%d' % (tag, s)] = d
    for tag in ('CMR-T', 'CMR-L'):                                       # method M1 (METHOD_RULES.md)
        for s in SEEDS:
            d = OO + '/T2/cmr/%s_s%d/p%d' % (tag, s, point)
            if os.path.exists(d + '/_cmr_log.json'):
                rows['%s_s%d' % (tag, s)] = d
    for s in SEEDS:                                                      # method M2 (METHOD_RULES.md)
        d = OO + '/T2/tsel/TSEL_s%d/p%d' % (s, point)
        if os.path.exists(d + '/_tsel_log.json'):
            rows['TSEL_s%d' % s] = d
    for s in SEEDS:                                                      # method M4 (METHOD_RULES.md, 2026-12-10 01:04 ET)
        d = OO + '/T2/stack/STACK_s%d/p%d' % (s, point)
        if os.path.exists(d + '/_stack_log.json'):
            rows['STACK_s%d' % s] = d
    for d in sorted(glob.glob(OO + '/T1/rows/*/p%d' % point)):          # T1 variants: T1/rows/<NAME>/p<k>/<item>.npz + COMPLETE
        if os.path.exists(d + '/COMPLETE'):
            rows[d.split('/')[-2]] = d
    return rows


def cmd_pins():
    for point in POINTS:
        cur = json.load(open(CC % point))
        pins = [dict(o) for o in cur['pins']]
        meta = {(o['scene'], o['object']): o for o in pins if o['method'] == 'FROZEN'}
        scenes = sorted({o['scene'] for o in pins})
        its = runs_items(point)
        assert set(its) == set(scenes)
        floor = H.d_floor()
        added = {}
        for name, d in extra_sample_rows(point).items():
            n = 0
            for s in scenes:
                f = d + '/' + its[s]['item'] + '.npz'
                if not os.path.exists(f):
                    raise SystemExit('%s: %s missing (no row may skip a sequence)' % (name, f))
                truth = dict(np.load(its[s]['sealed']))
                for r in H.score_item(np.load(f), truth, floor):
                    if r['role'] != 2:
                        continue
                    m = meta[(s, r['object'])]
                    pins.append(dict(method=name, scene=s, object=r['object'], outcome=r['outcome'], fell=r['fell'], brier=r['brier'],
                                     brier_fell=r['brier_fell'], covered=r['covered'], split=m['split'], **{'class': m['class']}, p=r['p'], p_fell=r['p_fell']))
                    n += 1
            added[name] = n
        for teacher, name in (('A0', 'T-PLATT'), ('STEPB2M', 'L-PLATT')):
            fn = OO + '/T2/egb/features_%s_p%d.json' % (teacher, point)
            if not os.path.exists(fn):
                continue
            F = json.load(open(fn))
            assert F['set_hash'] == set_hash(scenes)
            for r in F['rows']:
                m = meta[(r['scene'], r['object'])]
                assert m['outcome'] == r['y'] and m['fell'] == r['yf']
                pins.append(dict(method=name, scene=r['scene'], object=r['object'], outcome=r['y'], fell=r['yf'],
                                 brier=(r['p_platt'] - r['y']) ** 2, brier_fell=(r['pf_platt'] - r['yf']) ** 2, covered=None,
                                 split=m['split'], **{'class': m['class']}, p=r['p_platt'], p_fell=r['pf_platt']))
            added[name] = len(F['rows'])
        for vname, vf in (('VIDEO', OO + '/T3/video_p%d.json' % point),           # VIDEO-K (seeds 0-3): {scene|object: p} (moved only)
                          ('VIDEO-K8', OO + '/T3/video_k8_p%d.json' % point)):     # robustness: seeds 0-7 where the filler ran
            if os.path.exists(vf):
                V = json.load(open(vf))
                for key, p in V['p'].items():
                    s, o = key.rsplit('|', 1); m = meta[(s, int(o))]
                    pins.append(dict(method=vname, scene=s, object=int(o), outcome=m['outcome'], fell=m['fell'], brier=(p - m['outcome']) ** 2,
                                     brier_fell=None, covered=None, split=m['split'], **{'class': m['class']}, p=p, p_fell=None))
                added[vname] = len(V['p'])
        for o in pins:                                                     # p from Brier for the official rows (B1)
            if 'p' not in o:
                o['p'] = 1 - np.sqrt(o['brier']) if o['outcome'] == 1 else np.sqrt(o['brier'])
                o['p_fell'] = 1 - np.sqrt(o['brier_fell']) if o['fell'] == 1 else np.sqrt(o['brier_fell'])
        check01(pins)
        json.dump(dict(point=point, set_hash=set_hash(scenes), added=added, pins=pins), open(SC + '/pins_p%d.json' % point, 'w'))
        print('p%d' % point, 'set', set_hash(scenes), 'added', added, flush=True)


# ----------------------------------------------------------------------------------------------- joint scores
def energy_score(X, w, y):
    """X (M, D) members, w (M,) weights, y (D,) truth: E|X-y| - 0.5 E|X-X'| (metres)"""
    w = w / w.sum()
    t1 = float(w @ np.linalg.norm(X - y, axis=1))
    u, inv = np.unique(X, axis=0, return_inverse=True)                    # collapsed particles: pairwise over unique members
    wu = np.bincount(inv.ravel(), weights=w, minlength=len(u))
    G = u @ u.T; n2 = np.diag(G)
    Dm = np.sqrt(np.maximum(n2[:, None] + n2[None, :] - 2 * G, 0))
    return t1 - 0.5 * float(wu @ Dm @ wu)


def outside(Pm, Qm, w, truth, ks, item, m=16):
    rng = np.random.default_rng([0, zlib.crc32(item.encode())])
    w = w / w.sum()
    idx = rng.choice(len(w), size=m, p=w)
    cnt = []
    for i in idx:
        c = 0
        for k in ks:
            c += int(H.outcome(truth['turn_position'][k], truth['turn_quaternion'][k], Pm[i, k], Qm[i, k])[0] > 0)
        cnt.append(c)
    real = sum(int(H.outcome(truth['turn_position'][k], truth['turn_quaternion'][k], truth['return_position'][k], truth['return_quaternion'][k])[0] > 0) for k in ks)
    return float(real < min(cnt) or real > max(cnt)), real, cnt


def cmd_joint(quick=False):
    for point in POINTS:
        its = runs_items(point)
        rows = {'A0': None, 'STEPB2M': None}
        rows.update(extra_sample_rows(point))
        res = {}
        fn = SC + '/joint_p%d.json' % point
        old = json.load(open(fn)) if os.path.exists(fn) and not quick else {}
        for name, d in rows.items():
            if name in old.get('rows', {}):
                res[name] = old['rows'][name]; continue
            per = {}
            for s in sorted(its)[:4] if quick else sorted(its):
                it = its[s]
                truth = dict(np.load(it['sealed']))
                f = it[name] if d is None else d + '/' + it['item'] + '.npz'
                fc = np.load(f)
                ks = [k for k in range(len(truth['role'])) if truth['role'][k] == 2 and truth['turn_valid'][k] and truth['return_valid'][k]]
                P, Q, w = np.asarray(fc['position'], float), np.asarray(fc['quaternion'], float), np.asarray(fc['weight'], float)
                X = P[:, ks].reshape(len(w), -1); y = truth['return_position'][ks].reshape(-1)
                es = energy_score(X, w, y)
                out, real, cnt = outside(P, Q, w, truth, ks, it['item'])
                per[s] = dict(es=es, outside=out, real_moved=real, draws=cnt)
            res[name] = per
            print('p%d' % point, name, 'ES %.4f outside %.3f' % (np.mean([v['es'] for v in per.values()]), np.mean([v['outside'] for v in per.values()])), flush=True)
            if not quick:
                json.dump(dict(point=point, rows=res), open(fn, 'w'))
        if not quick:                     # also after the loop: cached rows after the last new row were dropped (fixed Dec 10)
            json.dump(dict(point=point, rows=res), open(fn, 'w'))
        if quick:
            print(json.dumps({k: list(v.values())[0] for k, v in res.items()})[:800])


# ----------------------------------------------------------------------------------------------- stats and decisions
def per_rec(pins, method, key, subset=None):
    d = {}
    for o in pins:
        if o['method'] != method or o.get(key) is None or (subset and o['split'] != subset):
            continue
        d.setdefault(o['scene'], []).append(o[key])
    return {s: float(np.mean(v)) for s, v in d.items()}


def ci(v):
    bs = H.boot(np.asarray(v, float))
    return float(np.mean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), bs


def paired(a, b):
    S = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in S])
    m, lo, hi, bs = ci(d)
    return dict(mean=m, lo=lo, hi=hi, n=len(S)), bs


def holm(ps, alpha=0.05):
    o = np.argsort(ps); rej = [False] * len(ps)
    for r, i in enumerate(o):
        if ps[i] <= alpha / (len(ps) - r):
            rej[i] = True
        else:
            break
    return rej


T1NAMES = ('A0N4000', 'A0FIX', 'A0FPS16', 'A0FPS20')


def decide_f1(P, D):
    """B5 F1. CONFIRMED: at +0 (all pins) video recall of really-moved pins (p >= 0.5) is at most half of A0's recall, with the paired CI
    of (A0 - video) above 0; AND at +8 the video's mean p on survivors is within +-0.03 of the real rate. If the video's moved Brier at
    +0 is within +-0.02 of A0's (CI inside): "video tracks the unseen chain" (F1 dead). Pins: those the read-out could read (video
    has a p); A0 restricted to the same pins for recall. Bootstrap: H.boot over recordings (10,000, default_rng(0)), ratio of sums."""
    if not all(any(o['method'] == 'VIDEO' for o in P[p]['pins']) for p in (0, 8)):
        return dict(verdict='PENDING: video row not complete at +0 and +8')
    p0 = P[0]['pins']
    vk = {(o['scene'], o['object']): o for o in p0 if o['method'] == 'VIDEO'}
    ak = {(o['scene'], o['object']): o for o in p0 if o['method'] == 'A0' and (o['scene'], o['object']) in vk}
    moved = [k for k in ak if ak[k]['outcome'] == 1]
    scenes = sorted({k[0] for k in moved})
    X = np.zeros((len(scenes), 3))
    for k in moved:
        i = scenes.index(k[0]); X[i, 0] += ak[k]['p'] >= 0.5; X[i, 1] += vk[k]['p'] >= 0.5; X[i, 2] += 1
    rA, rV = X[:, 0].sum() / X[:, 2].sum(), X[:, 1].sum() / X[:, 2].sum()
    bs = H.boot(X)                                         # (B, 3) resampled means; ratios of means = ratios of sums
    dB = bs[:, 0] / bs[:, 2] - bs[:, 1] / bs[:, 2]
    rec = dict(A0=float(rA), VIDEO=float(rV), diff_A0_minus_video=dict(mean=float(rA - rV), lo=float(np.percentile(dB, 2.5)), hi=float(np.percentile(dB, 97.5))),
               n_moved_pins=len(moved), n_rec=len(scenes))
    c1 = rV <= 0.5 * rA and rec['diff_A0_minus_video']['lo'] > 0
    s8 = [o for o in P[8]['pins'] if o['method'] == 'VIDEO' and o['split'] == 'undecided']
    mp, real = float(np.mean([o['p'] for o in s8])), float(np.mean([o['outcome'] for o in s8]))
    c2 = abs(mp - real) <= 0.03
    br = D.get((0, 'all', 'brier', 'VIDEO', 'A0'))
    br = br[0] if br else None
    dead = br is not None and br['lo'] >= -0.02 and br['hi'] <= 0.02
    # AMENDMENT A-F1 (CORRECTION 3 item 4, Bobby 16:30 ET; written 17:34 ET before any video row was scored): same-instrument
    # conditions. The E3 read-out applied to the REAL t_return frames of the same pins (T3/readout_real.json).
    rr = json.load(open(OO + '/T3/readout_real.json'))
    rd = {(s, int(k)): v['moved'] for s, d in rr['pins'].items() for k, v in d.items()}
    I = json.load(open(OO + '/logs/readout_instrument.json'))
    inst_recall0 = I['0|all|recall_moved']['value']
    mk = [k for k in moved if k in rd]
    sc2 = sorted({k[0] for k in mk})
    Y = np.zeros((len(sc2), 3))
    for k in mk:
        i = sc2.index(k[0]); Y[i, 0] += rd[k]; Y[i, 1] += vk[k]['p'] >= 0.5; Y[i, 2] += 1
    bsy = H.boot(Y)
    dY = bsy[:, 0] / bsy[:, 2] - bsy[:, 1] / bsy[:, 2]
    rR, rV2 = Y[:, 0].sum() / Y[:, 2].sum(), Y[:, 1].sum() / Y[:, 2].sum()
    same0 = dict(readout_real=float(rR), VIDEO=float(rV2), n_moved_pins=len(mk), n_rec=len(sc2),
                 diff_readout_minus_video=dict(mean=float(rR - rV2), lo=float(np.percentile(dY, 2.5)), hi=float(np.percentile(dY, 97.5))))
    c1b = rV2 <= 0.5 * rR and same0['diff_readout_minus_video']['lo'] > 0
    s8k = [(o['scene'], int(o['object'])) for o in s8 if (o['scene'], int(o['object'])) in rd]
    vp8 = {(o['scene'], int(o['object'])): o['p'] for o in s8}
    inst8 = float(np.mean([rd[k] for k in s8k])); vid8 = float(np.mean([vp8[k] for k in s8k]))
    same8 = dict(readout_call_rate_real=inst8, video_mean_p=vid8, n_pins=len(s8k), within_003=bool(abs(vid8 - inst8) <= 0.03))
    c2b = same8['within_003']
    if inst_recall0 < 0.5:
        v = 'INCONCLUSIVE (instrument: read-out recall on real movers at +0 %.3f < 0.5)' % inst_recall0
    elif dead:
        v = 'F1 DEAD: video tracks the unseen chain'
    else:
        v = 'CONFIRMED' if (c1 and c2 and c1b and c2b) else 'NOT CONFIRMED'
    return dict(recall_p0=rec, recall_criterion=bool(c1), survivors_p8=dict(video_mean_p=mp, real_rate=real, n_pins=len(s8), within_003=bool(c2)),
                same_instrument_p0=same0, same_instrument_criterion_p0=bool(c1b), same_instrument_p8=same8,
                instrument_recall_p0=inst_recall0, brier_p0_video_minus_A0=br, dead=bool(dead),
                original_rule_verdict=('F1 DEAD' if dead else 'CONFIRMED' if c1 and c2 else 'NOT CONFIRMED'), verdict=v + ' (EXPLORATORY)')


def decide_method_m1(P, J, D, methods, which=(('M1', 'CMR-T', 'A0'), ('M1', 'CMR-L', 'STEPB2M'), ('M2', 'TSEL', 'A0'), ('M4', 'STACK', 'A0'), ('M5', 'EGB-F', 'A0'))):
    """METHOD_RULES.md M1 (written 2026-12-09 21:17 ET before any test): W1-W5 for CMR-T (teacher A0) and CMR-L (STEPB2M)."""
    out = {}
    comps = ('T-PLATT', 'CLIMRANK', 'FROZEN')
    best = {}
    for p in POINTS:
        for key in ('brier', 'brier_fell'):
            means = {c: np.mean(list(per_rec(P[p]['pins'], c, key).values())) for c in comps if c in methods[p]}
            best[(p, key)] = min(means, key=means.get)
    for entry, tag, T in which:
        seeds = [m for m in methods[8] if m.startswith(tag)]
        if any(tag not in ' '.join(methods[p]) for p in POINTS):          # a method row missing at some point: not judged
            if seeds:
                out[entry + '_' + tag] = dict(verdict='INCONCLUSIVE: row missing at some point', rule='METHOD_RULES.md ' + entry)
            continue
        if not seeds:
            continue
        per = {}
        for e in seeds:
            c1 = D[(8, 'all', 'brier_fell', e, best[(8, 'brier_fell')])][0]
            c2 = D[(8, 'all', 'brier', e, best[(8, 'brier')])][0]
            ps, tests = [], []
            for p in (0, 2):
                for key in ('brier', 'brier_fell'):
                    r, bs = D[(p, 'all', key, e, best[(p, key)])]
                    ps.append((1 + np.sum(bs >= 0.01)) / (1 + len(bs))); tests.append(('+%d' % p, key, best[(p, key)], r))
            rej = holm(ps)
            joint = {}
            for p in POINTS:
                je, jt, jf = J[p].get(e), J[p].get(T), J[p].get('FROZEN')
                if je and jt:
                    S = sorted(set(je) & set(jt))
                    m_, lo, hi, _ = ci([je[s]['es'] - jt[s]['es'] for s in S])
                    joint['+%d' % p] = dict(es_minus_teacher=dict(mean=m_, lo=lo, hi=hi, n=len(S)), ok=bool(hi < 0),
                                           outside_method=float(np.mean([je[s]['outside'] for s in S])),
                                           outside_teacher=float(np.mean([jt[s]['outside'] for s in S])), ideal=2 / 17)
                else:
                    joint['+%d' % p] = dict(ok=None, note='joint scores not computed')
            w1, weak1, w2 = c1['hi'] < -0.01, c1['hi'] < 0, c2['mean'] <= 0.01
            w3 = all(rej)
            w4 = all(v['ok'] for v in joint.values()) if all(v['ok'] is not None for v in joint.values()) else None
            per[e] = dict(W1_fell_p8_vs_best=dict(best=best[(8, 'brier_fell')], **c1), W2_moved_p8_vs_best=dict(best=best[(8, 'brier')], **c2),
                          W3_early=[dict(point=t[0], target='moved' if t[1] == 'brier' else 'fell', best=t[2], mean=t[3]['mean'], lo=t[3]['lo'],
                                         hi=t[3]['hi'], p=float(pp), rejected=bool(rj)) for t, pp, rj in zip(tests, ps, rej)],
                          W4_joint=joint, ok=dict(W1=w1, W1_weak=weak1, W2=w2, W3=w3, W4=w4))
        if any(v['ok']['W4'] is None for v in per.values()):
            verdict = 'PENDING (joint scores missing)'
        elif len(seeds) == 3 and all(v['ok']['W1'] and v['ok']['W2'] and v['ok']['W3'] and v['ok']['W4'] for v in per.values()):
            verdict = 'GO'
        elif len(seeds) == 3 and all(v['ok']['W1_weak'] and v['ok']['W2'] and v['ok']['W3'] and v['ok']['W4'] for v in per.values()):
            verdict = 'WEAK-GO'
        else:
            verdict = 'NO-GO'
        out[entry + '_' + tag] = dict(rule='METHOD_RULES.md %s (written before its test; see the entry)' % entry, teacher=T,
                                strongest_baseline={'+%d|%s' % (p, 'moved' if k == 'brier' else 'fell'): v for (p, k), v in best.items()},
                                seeds=per, verdict=verdict + ' (EXPLORATORY: dev set)')
    return out


def cmd_decide():
    P = {p: json.load(open(SC + '/pins_p%d.json' % p)) for p in POINTS}
    J = {p: (json.load(open(SC + '/joint_p%d.json' % p))['rows'] if os.path.exists(SC + '/joint_p%d.json' % p) else {}) for p in POINTS}
    hashes = {p: P[p]['set_hash'] for p in POINTS}
    assert len(set(hashes.values())) == 1, hashes
    src = {p: 'oov2/T2/scores/pins_p%d.json' % p for p in POINTS}
    methods = {p: sorted({o['method'] for o in P[p]['pins']}) for p in POINTS}
    # table 1: per row, point, subset: pin-mean predicted rate, real rate, per-recording mean Brier with CI
    lines = ['point,subset,row,n_pins,n_rec,real_moved_rate,pred_moved_rate,real_fell_rate,pred_fell_rate,brier_moved,ci_lo,ci_hi,brier_fell,ci_lo_f,ci_hi_f,source']
    for p in POINTS:
        pins = P[p]['pins']
        for sub in ('all', 'undecided', 'visible'):
            for m in methods[p]:
                q = [o for o in pins if o['method'] == m and (sub == 'all' or o['split'] == sub)]
                if not q:
                    continue
                bm = per_rec(pins, m, 'brier', None if sub == 'all' else sub)
                bf = per_rec(pins, m, 'brier_fell', None if sub == 'all' else sub)
                a = ci(list(bm.values()))
                f = ci(list(bf.values())) if bf else (float('nan'),) * 3
                pf = [o['p_fell'] for o in q if o.get('p_fell') is not None]
                lines.append('%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s' % (
                    p, sub, m, len(q), len(bm), np.mean([o['outcome'] for o in q]), np.mean([o['p'] for o in q]), np.mean([o['fell'] for o in q]),
                    '%.4f' % np.mean(pf) if pf else '', a[0], a[1], a[2], f[0], f[1], f[2], src[p]))
    open(OO + '/tables/rows_by_point.csv', 'w').write('\n'.join(lines) + '\n')
    # paired differences
    dl = ['point,subset,target,a,b,mean_a_minus_b,ci_lo,ci_hi,n_rec,source']
    D = {}

    def pd(p, sub, key, a, b):
        pins = P[p]['pins']
        ra, rb = per_rec(pins, a, key, None if sub == 'all' else sub), per_rec(pins, b, key, None if sub == 'all' else sub)
        if not ra or not rb:
            return None
        r, bs = paired(ra, rb)
        D[(p, sub, key, a, b)] = (r, bs)
        dl.append('%d,%s,%s,%s,%s,%.4f,%.4f,%.4f,%d,%s' % (p, sub, 'moved' if key == 'brier' else 'fell', a, b, r['mean'], r['lo'], r['hi'], r['n'], src[p]))
        return r
    # session B: EGB-F (M5, methods/c_fixegb.md) is paired like the other A0-side methods (cmrT)
    egbT = [m for m in methods[8] if m.startswith('EGB-T')]; egbL = [m for m in methods[8] if m.startswith('EGB-L')]
    cmrT = [m for m in methods[8] if m.startswith('CMR-T') or m.startswith('TSEL') or m.startswith('STACK') or m.startswith('EGB-F')]; cmrL = [m for m in methods[8] if m.startswith('CMR-L')]
    for p in POINTS:
        for sub in ('all', 'undecided', 'visible'):
            for key in ('brier', 'brier_fell'):
                for a, b in [('FROZEN', 'A0'), ('STEPB2M', 'A0'), ('FROZEN', 'STEPB2M'), ('ORACLE', 'A0'), ('CLIMRANK', 'A0'), ('T-PLATT', 'A0'), ('L-PLATT', 'STEPB2M')] + \
                        [(e, 'A0') for e in egbT] + [(e, 'STEPB2M') for e in egbL] + \
                        [(e, c) for e in egbT + egbL for c in ('FROZEN', 'CLIMRANK', 'T-PLATT', 'L-PLATT')] + \
                        [(e, 'A0') for e in cmrT] + [(e, 'STEPB2M') for e in cmrL] + \
                        [(e, c) for e in cmrT + cmrL for c in ('FROZEN', 'CLIMRANK', 'T-PLATT', 'EGB-T_s0', 'EGB-L_s0')] + \
                        [(m, 'A0') for m in methods[p] if m.startswith('A0-') or m in T1NAMES] + [('VIDEO', 'A0'), ('VIDEO', 'FROZEN'), ('VIDEO-K8', 'A0'), ('VIDEO-K8', 'FROZEN')]:
                    if a in methods[p] and b in methods[p]:
                        pd(p, sub, key, a, b)
    open(OO + '/tables/paired_differences.csv', 'w').write('\n'.join(dl) + '\n')
    dec = {'set_hash': hashes[8]}
    # F2
    g0b = json.load(open(OO + '/logs/g0b.json')) if os.path.exists(OO + '/logs/g0b.json') else {'G0b': 'NOT RUN'}
    g0a = 'PASS'
    f2 = {}
    for key in ('brier', 'brier_fell'):
        r = D[(8, 'undecided', key, 'FROZEN', 'A0')][0]
        f2[key] = r
    if all(f2[k]['hi'] < -0.02 for k in f2):
        v = 'CONFIRMED'
    elif any(f2[k]['lo'] <= 0 <= f2[k]['hi'] for k in f2):
        v = 'NOT CONFIRMED'
    else:
        v = 'WEAK'
    if g0b.get('G0b') != 'PASS':
        v = 'INCONCLUSIVE (G0b %s; rule value would be %s)' % (g0b.get('G0b'), v)
    dec['F2'] = dict(rule='FROZEN - T on +8 survivors, CI below -0.02 for moved and fell; T = A0', moved=f2['brier'], fell=f2['brier_fell'], verdict=v, G0a=g0a, G0b=g0b.get('G0b'))
    # M
    for tag, T, platt in (('EGB-T', 'A0', 'T-PLATT'), ('EGB-L', 'STEPB2M', 'L-PLATT')):
        seeds = [m for m in methods[8] if m.startswith(tag)]
        if not seeds:
            continue
        pins8 = P[8]['pins']
        means = {c: {k: np.mean(list(per_rec(pins8, c, k).values())) for k in ('brier', 'brier_fell')} for c in (platt, 'CLIMRANK', 'FROZEN')}
        best_f = min(means, key=lambda c: means[c]['brier_fell']); best_m = min(means, key=lambda c: means[c]['brier'])
        per_seed = {}
        for e in seeds:
            c1 = D[(8, 'all', 'brier_fell', e, best_f)][0]
            c2 = D[(8, 'all', 'brier', e, best_m)][0]
            ps, tests = [], []
            for p in (0, 2):
                for key in ('brier', 'brier_fell'):
                    r, bs = D[(p, 'all', key, e, T)]
                    ps.append((1 + np.sum(bs >= 0.01)) / (1 + len(bs))); tests.append(('+%d' % p, key, r))
            rej = holm(ps)
            je, jt = J[8].get(e), J[8].get(T)
            if je and jt:
                S = sorted(set(je) & set(jt))
                esd, lo, hi, _ = ci([je[s]['es'] - jt[s]['es'] for s in S])
                oe, ot = np.mean([je[s]['outside'] for s in S]), np.mean([jt[s]['outside'] for s in S])
                c4 = dict(es_diff=dict(mean=esd, lo=lo, hi=hi), outside_egb=oe, outside_teacher=ot, ideal=2 / 17,
                          ok=bool(hi < 0 and abs(oe - 2 / 17) < abs(ot - 2 / 17)))
            else:
                c4 = dict(ok=None, note='joint scores not computed')
            ok1 = c1['hi'] < -0.01; weak1 = c1['hi'] < 0; ok2 = c2['mean'] <= 0.01; ok3 = all(rej)
            per_seed[e] = dict(fell_vs_best=dict(best=best_f, **c1), moved_vs_best=dict(best=best_m, **c2),
                               early_noninferiority=[dict(point=t[0], target='moved' if t[1] == 'brier' else 'fell', mean=t[2]['mean'], lo=t[2]['lo'], hi=t[2]['hi'], p=float(pp), rejected=bool(rj))
                                                     for t, pp, rj in zip(tests, ps, rej)],
                               joint=c4, ok_fell=ok1, weak_fell=weak1, ok_moved=ok2, ok_early=ok3, ok_joint=c4['ok'])
        allok = all(v['ok_fell'] and v['ok_moved'] and v['ok_early'] and v['ok_joint'] for v in per_seed.values())
        allweak = all(v['weak_fell'] and v['ok_moved'] and v['ok_early'] and v['ok_joint'] for v in per_seed.values())
        verdict = 'GO' if allok and len(seeds) == 3 else 'WEAK-GO' if allweak and len(seeds) == 3 else 'NO-GO'
        if any(v['ok_joint'] is None for v in per_seed.values()):
            verdict = 'PENDING (joint scores missing; marginal parts: %s)' % ('all hold' if all(v['ok_fell'] and v['ok_moved'] and v['ok_early'] for v in per_seed.values()) else 'not all hold')
        # the joint criterion names no point: applied at +8 above; here also at +0 and +2 (reported beside, alternative reading)
        jall = {}
        for e in seeds:
            for p in (0, 2):
                je, jt = J[p].get(e), J[p].get(T)
                if je and jt:
                    S = sorted(set(je) & set(jt))
                    esd, lo, hi, _ = ci([je[s]['es'] - jt[s]['es'] for s in S])
                    oe, ot = np.mean([je[s]['outside'] for s in S]), np.mean([jt[s]['outside'] for s in S])
                    jall['%s|+%d' % (e, p)] = dict(es_diff=dict(mean=esd, lo=lo, hi=hi), outside_egb=oe, outside_teacher=ot,
                                                   ok=bool(hi < 0 and abs(oe - 2 / 17) < abs(ot - 2 / 17)))
        alt_ok = all(v['ok'] for v in jall.values()) if jall else None
        alt = verdict if alt_ok else ('NO-GO' if verdict in ('GO', 'WEAK-GO') else verdict)
        dec['M_' + tag] = dict(teacher=T, best_fell=best_f, best_moved=best_m, comparator_means_p8=means, seeds=per_seed, verdict=verdict + ' (EXPLORATORY: dev set)',
                               joint_at_0_and_2=jall, verdict_if_joint_read_at_every_point=alt + ' (EXPLORATORY: dev set)')
    # over-prediction on +8 survivors (B1: per recording mean of p - real over survivor pins) and rule C for T1 variants
    T1 = [m for m in methods[8] if m in ('A0N4000', 'A0FIX', 'A0FPS16', 'A0FPS20')]
    pins8 = P[8]['pins']

    def over(m):
        d = {}
        for o in pins8:
            if o['method'] == m and o['split'] == 'undecided':
                d.setdefault(o['scene'], []).append(o['p'] - o['outcome'])
        return {s: float(np.mean(v)) for s, v in d.items()}
    ol = ['row,mean_overprediction,ci_lo,ci_hi,share_recordings_above_0,n_rec,paired_minus_A0,ci_lo_paired,ci_hi_paired,source']
    OV = {}
    for m in methods[8]:
        if m in ('FROZEN', 'CLIM', 'CLIMRANK', 'B2', 'VIDEO', 'VIDEO-K8'):
            continue
        om = over(m); OV[m] = om
        a = ci(list(om.values()))
        pr = paired(om, over('A0'))[0] if m != 'A0' else dict(mean=0, lo=0, hi=0)
        ol.append('%s,%.4f,%.4f,%.4f,%.3f,%d,%.4f,%.4f,%.4f,%s' % (m, a[0], a[1], a[2], np.mean([v > 0 for v in om.values()]), len(om), pr['mean'], pr['lo'], pr['hi'], src[8]))
    open(OO + '/tables/overprediction_p8_survivors.csv', 'w').write('\n'.join(ol) + '\n')
    a0o = np.mean(list(OV['A0'].values()))
    for m in T1:
        pr = paired(OV[m], OV['A0'])[0]
        mv = D.get((8, 'visible', 'brier', m, 'A0'))
        mv = mv[0]['mean'] if mv else None
        assim = json.load(open(OO + '/T1/rows/%s/assim.json' % m)) if os.path.exists(OO + '/T1/rows/%s/assim.json' % m) else {}
        uf = float(np.median([v['unique_final'] for v in assim.values() if 'unique_final' in v])) if assim else None
        ok = np.mean(list(OV[m].values())) <= 0.5 * a0o and pr['hi'] < 0 and mv is not None and mv <= 0.01
        v = 'INCONCLUSIVE (median unique_final %s < 10)' % uf if (uf is not None and uf < 10) else ('EXPLAINS PART OF F2' if ok else 'DOES NOT EXPLAIN')
        dec['C_' + m] = dict(overprediction=float(np.mean(list(OV[m].values()))), A0_overprediction=float(a0o), paired=pr,
                             movers_brier_minus_A0=mv, median_unique_final=uf, verdict=v + ' (EXPLORATORY)')
    if not T1:
        dec['C'] = dict(verdict='PENDING: no T1 variant complete yet (riders on jobs oov2-vid-a / oov2-vid-b)')
    dec['F1'] = decide_f1(P, D)
    dec.update(decide_method_m1(P, J, D, methods))
    json.dump(dec, open(OO + '/logs/decisions.json', 'w'), indent=1, default=float)
    print(json.dumps(dec, indent=1, default=float)[:6000])


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'pins':
        cmd_pins()
    elif c == 'joint':
        cmd_joint('--quick' in sys.argv)
    elif c == 'decide':
        cmd_decide()
