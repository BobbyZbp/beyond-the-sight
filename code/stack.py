"""STACK — METHOD_RULES.md entry M4 (written 2026-12-10 01:04 ET, before any mixture was formed or scored).
Per point and held-out layout fold: choose (mixture weights alpha over the complete teacher variants on the simplex grid with
step 0.25, option = identity or one of M1's 9 CMR reweightings of the pooled members) with the lowest mean energy score (seed 0)
over the OTHER 4 folds. Output N 1000 equal-weight members by seeded systematic resampling, seeds 0, 1, 2.
  python stack.py --point 0|2|8 [--quick]
Output: T2/stack/STACK_s<seed>/p<k>/<item>.npz + _stack_log.json; T2/stack/select_p<k>.json; one line per candidate in
logs/method_variants.jsonl. --quick: 2 recordings per fold, grid step 0.5 (15 mixtures), output T2/stack_quick, plus a numeric
check of the mixture identity ES(sum a_i F_i, y) = sum a_i ES(F_i, y) - 1/4 sum_ij a_i a_j ED(F_i, F_j).
CPU only, single process; reads TRAIN only (E.items_for asserts '/train/'). Memory: only energy scores are kept per candidate;
the chosen candidate's weights are rebuilt for the output.
"""
import argparse, itertools, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import tsel as T                     # noqa: E402
from score import energy_score       # noqa: E402

OO = E.OO
N = E.N
CANDS = T.CANDS                      # ['A0', 'A0N4000', 'A0FIX', 'A0FPS16', 'A0FPS20']; A0 first (its persistence member is used)
OPTIONS = T.OPTIONS                  # identity + M1's 9 (eps, rho)


def simplex(n, parts):
    return [tuple(c / parts for c in x) for x in itertools.product(range(parts + 1), repeat=n) if sum(x) == parts]


def pool(ds, alpha):
    """ds: prep_item dicts in CANDS order (members, then one persistence member last). alpha: mixture weights.
    Pooled members of the components with alpha > 0, weight alpha_M x w_M; persistence member = A0's (ds[0])."""
    keep = [i for i, a in enumerate(alpha) if a > 0]
    d = dict(ds[0])
    d['P'] = np.concatenate([ds[i]['P'][:-1] for i in keep] + [ds[0]['P'][-1:]])
    d['Q'] = np.concatenate([ds[i]['Q'][:-1] for i in keep] + [ds[0]['Q'][-1:]])
    d['A'] = np.concatenate([ds[i]['A'][:-1] for i in keep] + [ds[0]['A'][-1:]])
    w = np.concatenate([alpha[i] * ds[i]['w'] for i in keep])
    d['w'] = w / w.sum()
    return d


def weights(d, oi):
    kind, eps, rho = OPTIONS[oi]
    if kind == 'identity':
        return np.concatenate([d['w'], [0.0]])
    w, _ = C.weights_for(d, eps, rho)
    return w


def identity_check():
    """mixture identity on weighted members (no resampling): exact up to rounding."""
    rng = np.random.default_rng(0)
    Fs = [(rng.normal(m, 1.0, (40, 3)), rng.dirichlet(np.ones(40))) for m in (0.0, 0.7, -0.4)]
    y = rng.normal(0, 1, 3); a = np.array([0.5, 0.25, 0.25])

    def cross(X, w, Z, v):
        return float(w @ np.linalg.norm(X[:, None] - Z[None], axis=2) @ v)
    lhs = energy_score(np.concatenate([X for X, _ in Fs]), np.concatenate([ai * w for ai, (_, w) in zip(a, Fs)]), y)
    S = [energy_score(X, w, y) for X, w in Fs]
    ED = [[2 * cross(Fs[i][0], Fs[i][1], Fs[j][0], Fs[j][1]) - cross(Fs[i][0], Fs[i][1], Fs[i][0], Fs[i][1])
           - cross(Fs[j][0], Fs[j][1], Fs[j][0], Fs[j][1]) for j in range(3)] for i in range(3)]
    rhs = float(a @ S) - 0.25 * sum(a[i] * a[j] * ED[i][j] for i in range(3) for j in range(3))
    assert abs(lhs - rhs) < 1e-9 and min(min(r) for r in ED) > -1e-9, (lhs, rhs)
    print('identity check PASS: mixture %.6f = weighted mean %.6f - %.6f' % (lhs, float(a @ S), float(a @ S) - rhs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, required=True, choices=[0, 2, 8])
    ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    if a.quick:
        identity_check()
    F = json.load(open(OO + '/T2/egb/features_A0_p%d.json' % a.point))      # targets: cross-fitted A0 marginals (as M1, M2)
    rows = F['rows']
    its = E.items_for(a.point)
    assert F['set_hash'] == E.set_hash(its)
    fold = {r['scene']: r['fold'] for r in rows}
    scenes = sorted(fold)
    cands = [m for m in CANDS if T.complete(m, a.point)]
    assert cands[0] == 'A0'
    if a.quick:
        scenes = [s for f in range(5) for s in [x for x in scenes if fold[x] == f][:2]]
    base = OO + ('/T2/stack_quick' if a.quick else '/T2/stack')
    os.makedirs(base, exist_ok=True)
    if len(cands) < 2:
        json.dump(dict(point=a.point, verdict='INCONCLUSIVE: fewer than 2 complete candidate teachers', candidates=cands),
                  open(base + '/select_p%d.json' % a.point, 'w'), indent=1)
        print('INCONCLUSIVE at p%d: candidates' % a.point, cands); return
    mix = simplex(len(cands), 2 if a.quick else 4)
    keys = [(mi, oi) for mi in range(len(mix)) for oi in range(len(OPTIONS))]
    print('p%d candidates %s, %d mixtures x %d options, %d recordings' % (a.point, cands, len(mix), len(OPTIONS), len(scenes)), flush=True)
    ES = np.zeros((len(scenes), len(keys)))
    for si, s in enumerate(scenes):
        rs = [r for r in rows if r['scene'] == s]
        ds = []
        for M in cands:
            it = dict(its[s]); it[M] = T.teacher_path(its[s], M, a.point)
            ds.append(C.prep_item(it, rs, M))
        for mi, al in enumerate(mix):
            d = pool(ds, al)
            for oi in range(len(OPTIONS)):
                ES[si, mi * len(OPTIONS) + oi] = C.es_of(d, weights(d, oi), 0)
        if si % 10 == 0:
            print('recording %d/%d %.0fs' % (si + 1, len(scenes), time.time() - t0), flush=True)
    choice, table = {}, {}
    for fo in sorted(set(fold[s] for s in scenes)):
        other = [i for i, s in enumerate(scenes) if fold[s] != fo]
        assert other and not any(fold[scenes[i]] == fo for i in other)  # guard: a choice never sees its own fold
        m = ES[other].mean(axis=0)
        choice[fo] = keys[int(np.argmin(m))]
        table[fo] = dict(best=float(m.min()), pure_A0_identity=float(m[keys.index((mix.index(tuple([1.0] + [0.0] * (len(cands) - 1))), 0))]))
    sel = dict(point=a.point, candidates=cands, mixtures=mix, options=OPTIONS,
               choice={str(f): dict(alpha=dict(zip(cands, mix[k[0]])), option=OPTIONS[k[1]]) for f, k in choice.items()},
               mean_es_other_folds=table, seconds=time.time() - t0)
    json.dump(sel, open(base + '/select_p%d.json' % a.point, 'w'), indent=1)
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for j, k in enumerate(keys):
            fh.write(json.dumps(dict(time=time.strftime('%F %T'), method='M4 STACK', point=a.point, alpha=dict(zip(cands, mix[k[0]])),
                                     option=OPTIONS[k[1]], quick=a.quick, mean_es_all=float(ES[:, j].mean()),
                                     chosen_for_folds=[f for f in choice if choice[f] == k])) + '\n')
    for seed in [int(x) for x in a.seeds.split(',')]:
        out = base + '/STACK_s%d/p%d' % (seed, a.point)
        os.makedirs(out, exist_ok=True)
        log = {}
        for s in scenes:
            mi, oi = choice[fold[s]]
            rs = [r for r in rows if r['scene'] == s]
            ds = []
            for M in cands:
                it = dict(its[s]); it[M] = T.teacher_path(its[s], M, a.point)
                ds.append(C.prep_item(it, rs, M))
            d = pool(ds, mix[mi]); w = weights(d, oi)
            idx = C.systematic(w, seed, d['item'])
            np.savez(out + '/' + d['item'] + '.npz', position=d['P'][idx], quaternion=d['Q'][idx], weight=np.full(N, 1.0 / N))
            log[d['item']] = dict(alpha=dict(zip(cands, mix[mi])), option=OPTIONS[oi], w_persistence=float(w[-1]),
                                  ess=float(1 / np.sum(w ** 2)), members=len(w) - 1, n_unique_out=int(len(np.unique(idx))))
        guard = dict(set_hash=E.set_hash(its), items=len(log), mixtures_used=sorted({json.dumps(v['alpha'], sort_keys=True) for v in log.values()}))
        json.dump(dict(point=a.point, seed=seed, guard=guard, items=log), open(out + '/_stack_log.json', 'w'), indent=0)
        print('seed', seed, 'items', len(log), '%.0fs' % (time.time() - t0), flush=True)
    print('FINISHED')


if __name__ == '__main__':
    main()
