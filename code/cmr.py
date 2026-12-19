"""CMR — calibrated member reweighting (METHOD_RULES.md entry M1, written 2026-12-09 21:17 ET before any test).
Teacher members (whole simulated states) + one persistence member (last seen poses), reweighted by exponential tilting so the
moved/fell shares match EGB's cross-fitted calibrated marginals (soft constraints, KL to the teacher's weights). No pose is
borrowed between members. (eps, rho) chosen per held-out layout fold on the other folds' mean energy score (seed 0).
  python cmr.py --teacher A0|STEPB2M --point 0|2|8 [--quick]
Output: T2/cmr/<CMR-T|CMR-L>_s<seed>/p<k>/<item>.npz (N 1000, equal weights) + _cmr_log.json; T2/cmr/select_<teacher>_p<k>.json.
CPU only, single process. Reads TRAIN only (items_for asserts '/train/').
"""
import argparse, json, os, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402  items_for, last_valid, set_hash, N, H (harness)
from score import energy_score      # noqa: E402

H = E.H
OO = E.OO
N = E.N
GRID = [(e, r) for e in (0.001, 0.01, 0.05) for r in (0.003, 0.03, 0.3)]
ROWNAME = {'A0': 'CMR-T', 'STEPB2M': 'CMR-L'}


def tilt(w0, A, t, rho, iters=100):
    """argmin_w KL(w||w0) + 1/(2 rho) |E_w[A] - t|^2, via the dual min_th log sum w0 exp(A th) - th.t + rho/2 |th|^2"""
    th = np.zeros(A.shape[1])
    lw0 = np.log(np.maximum(w0, 1e-300))

    def f(th):
        z = lw0 + A @ th; m = z.max(); s = np.exp(z - m)
        return m + np.log(s.sum()) - th @ t + 0.5 * rho * th @ th, s / s.sum()
    val, w = f(th)
    for _ in range(iters):
        mu = w @ A
        g = mu - t + rho * th
        if np.abs(g).max() < 1e-9:
            break
        C = (A * w[:, None]).T @ A - np.outer(mu, mu) + rho * np.eye(A.shape[1])
        step = np.linalg.solve(C, g)
        a = 1.0
        while a > 1e-8:
            nv, nw = f(th - a * step)
            if nv <= val - 1e-4 * a * (g @ step):
                break
            a *= 0.5
        th, val, w = th - a * step, nv, nw
    return w, th


def systematic(w, seed, item):
    rng = np.random.default_rng([seed, zlib.crc32(item.encode())])
    u = (rng.uniform() + np.arange(N)) / N
    return np.minimum(np.searchsorted(np.cumsum(w / w.sum()), u), len(w) - 1)


def prep_item(it, rows, teacher):
    """members (N+1 incl. persistence), event matrix, targets, ES truth"""
    g = dict(np.load(it['seen'])); truth = dict(np.load(it['sealed']))
    fc = np.load(it[teacher])
    P, Q, w = np.asarray(fc['position'], float), np.asarray(fc['quaternion'], float), np.asarray(fc['weight'], float)
    w = w / w.sum()
    K = P.shape[1]
    top = int(np.argmax(w))
    Pp, Qp = P[top].copy(), Q[top].copy()
    n_fallback = 0
    for k in range(K):
        pl, ql = E.last_valid(g, k)
        if pl is None:
            n_fallback += 1
        else:
            Pp[k], Qp[k] = pl, ql
    P = np.concatenate([P, Pp[None]]); Q = np.concatenate([Q, Qp[None]])
    Pt, Qt = truth['turn_position'], truth['turn_quaternion']
    cols, tg = [], []
    Am, Af = [], []
    for r in rows:
        k = r['col']
        y, _, tl = H.outcome(Pt[k][None], Qt[k][None], P[:, k], Q[:, k])
        Am.append((y > 0).astype(float)); Af.append((tl > H.TILT_DEG).astype(float))
        cols.append(k); tg.append((r['p_star'], r['pf_star']))
    A = np.column_stack(Am + Af) if Am else np.zeros((len(P), 0))
    t = np.array([x[0] for x in tg] + [x[1] for x in tg])
    ks = [k for k in range(len(truth['role'])) if truth['role'][k] == 2 and truth['turn_valid'][k] and truth['return_valid'][k]]
    return dict(P=P, Q=Q, w=w, A=A, t=t, ks=ks, y=truth['return_position'][ks].reshape(-1), n_fallback=n_fallback, item=it['item'])


def weights_for(d, eps, rho):
    w0 = np.concatenate([(1 - eps) * d['w'], [eps]])
    if d['A'].shape[1] == 0:
        return w0, None
    w, th = tilt(w0, d['A'], d['t'], rho)
    return w, th


def es_of(d, w, seed):
    idx = systematic(w, seed, d['item'])
    X = d['P'][idx][:, d['ks']].reshape(N, -1)
    return energy_score(X, np.full(N, 1.0 / N), d['y'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher', required=True, choices=['A0', 'STEPB2M']); ap.add_argument('--point', type=int, required=True, choices=[0, 2, 8])
    ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    F = json.load(open(OO + '/T2/egb/features_%s_p%d.json' % (a.teacher, a.point)))
    rows = F['rows']
    its = E.items_for(a.point)
    assert F['set_hash'] == E.set_hash(its)
    scenes = sorted({r['scene'] for r in rows})
    fold0 = {r['scene']: r['fold'] for r in rows}
    if a.quick:
        scenes = [s for f in range(5) for s in [x for x in scenes if fold0[x] == f][:2]]
    fold = {r['scene']: r['fold'] for r in rows}
    base = OO + ('/T2/cmr_quick' if a.quick else '/T2/cmr')
    os.makedirs(base, exist_ok=True)
    D = {s: prep_item(its[s], [r for r in rows if r['scene'] == s], a.teacher) for s in scenes}
    print('prepared', len(D), '%.0fs' % (time.time() - t0), flush=True)
    # selection: ES of every (variant, recording), seed 0; choose per held-out fold on the other folds
    ES = {}
    W = {}
    for vi, (eps, rho) in enumerate(GRID):
        for s in scenes:
            w, th = weights_for(D[s], eps, rho)
            W[(vi, s)] = w
            ES[(vi, s)] = es_of(D[s], w, 0)
        print('variant', vi, (eps, rho), 'mean ES %.5f' % np.mean([ES[(vi, s)] for s in scenes]), '%.0fs' % (time.time() - t0), flush=True)
    choice = {}
    for fo in sorted(set(fold[s] for s in scenes)):
        other = [s for s in scenes if fold[s] != fo]
        assert not any(fold[s] == fo for s in other)                  # guard: no recording selected by a fit containing its fold
        m = [np.mean([ES[(vi, s)] for s in other]) if other else 0.0 for vi in range(len(GRID))]
        choice[fo] = int(np.argmin(m))
        choice['mean_es_other_folds_%d' % fo] = m
    json.dump(dict(teacher=a.teacher, point=a.point, grid=GRID, choice={str(k): v for k, v in choice.items()},
                   es={'%d|%s' % k: v for k, v in ES.items()}, seconds=time.time() - t0),
              open(base + '/select_%s_p%d.json' % (a.teacher, a.point), 'w'), indent=0)
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for vi, (eps, rho) in enumerate(GRID):
            fh.write(json.dumps(dict(time=time.strftime('%F %T'), method='M1 CMR', row=ROWNAME[a.teacher], point=a.point, variant=vi,
                                     eps=eps, rho=rho, quick=a.quick, mean_es_all=float(np.mean([ES[(vi, s)] for s in scenes])),
                                     chosen_for_folds=[fo for fo in range(5) if choice.get(fo) == vi])) + '\n')
    for seed in [int(x) for x in a.seeds.split(',')]:
        out = base + '/%s_s%d/p%d' % (ROWNAME[a.teacher], seed, a.point)
        os.makedirs(out, exist_ok=True)
        log = {}
        for s in scenes:
            d = D[s]; vi = choice[fold[s]]
            w = W[(vi, s)]
            idx = systematic(w, seed, d['item'])
            np.savez(out + '/' + d['item'] + '.npz', position=d['P'][idx], quaternion=d['Q'][idx], weight=np.full(N, 1.0 / N))
            sh = w @ d['A'] if d['A'].shape[1] else np.zeros(0)
            nk = d['A'].shape[1] // 2
            w0 = np.concatenate([(1 - GRID[vi][0]) * d['w'], [GRID[vi][0]]])
            log[d['item']] = dict(variant=vi, eps=GRID[vi][0], rho=GRID[vi][1], w_persistence=float(w[-1]),
                                  ess=float(1 / np.sum(w ** 2)), kl=float(np.sum(w * np.log(np.maximum(w, 1e-300) / np.maximum(w0, 1e-300)))),
                                  max_abs_share_minus_target_moved=float(np.abs(sh[:nk] - d['t'][:nk]).max()) if nk else 0.0,
                                  max_abs_share_minus_target_fell=float(np.abs(sh[nk:] - d['t'][nk:]).max()) if nk else 0.0,
                                  persistence_pose_fallbacks=d['n_fallback'], n_resampled_persistence=int(np.sum(idx == N)))
        guard = dict(set_hash=E.set_hash(its), items=len(log), weights_changed=int(sum(v['kl'] > 1e-9 for v in log.values())))
        json.dump(dict(teacher=a.teacher, point=a.point, seed=seed, guard=guard, items=log), open(out + '/_cmr_log.json', 'w'), indent=0)
        print('seed', seed, guard, '%.0fs' % (time.time() - t0), flush=True)
    print('FINISHED')


if __name__ == '__main__':
    main()
