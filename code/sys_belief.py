"""SYS-A belief (task card cards/A_physics_belief.md): corrected pin model A0FIX + cross-fitted evidence gate + reweighting +
K = 4 sampled whole-member futures. CPU only, single process; reads TRAIN dev only (egb.items_for asserts '/train/').

CHOICE RULE (written 2026-12-11 before the full set was run; --quick was run first):
  Per point k in {+0, +2, +8} and per held-out layout fold j (folds_by_layout_177_minimal.json):
  (1) Gate. egb.features('A0FIX', k) on all 126 dev recordings (q, qf, s = seen motion, d, f), egb.crossfit: logistic, L2 1e-3,
      per split survivor/mover, per target moved/fell; a recording's gate p*, pf* come from the fit on the other 4 folds only.
  (2) Reweighting option = one (eps, rho) of cmr.GRID (9 settings; identity is not an option). For a recording r of fold j the
      setting is argmin over the 9 settings of the mean energy score (cmr.es_of, seed 0, N 1000 systematic resample of
      cmr.weights_for: persistence member + exponential tilting toward the gate's p*, pf*) over the recordings of the other
      4 folds. To keep fold j's outcomes out of fold j's choice completely, the gate targets of those other-fold recordings
      are NESTED fits that exclude fold j as well (each other-fold recording is predicted by a fit on the remaining 3 folds).
      Ties: lowest grid index. If folds disagree, each recording uses its own fold's choice (no global re-pick afterwards);
      the spread is reported.
  (3) Outputs for recording r use r's fold choice with r's ordinary cross-fitted gate targets (fit on the other 4 folds).
  (4) K = 4 samples: systematic sampling (rng default_rng([seed, crc32(item)]), seed 0) of WHOLE A0FIX members only, from the
      tilted weights restricted to the 1000 A0FIX members and renormalised (the persistence member is built from last-seen
      poses, not simulated, so it is never sampled; its excluded weight is logged). NAIVE-K4: same sampler on the plain A0
      weights (no gate, no tilt, no persistence member).
  Every evaluated variant is logged in logs/method_variants.jsonl (method "SYS-A").

    python sys_belief.py --point 0|2|8 [--quick]    # gate, choice, ensembles, K4 samples, per-pin scores
    python sys_belief.py --table [--quick]          # tables/sys_belief.csv (quick: sys_quick/sys_belief_quick.csv)
--quick: gate fitted on all 126 (as in the full run), everything else on the first 2 recordings (sorted) of each fold;
outputs under oov2/sys_quick.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import argparse, json, sys, time, zlib, copy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402

H = E.H
OO = E.OO
N = E.N
K4 = 4
SEED = 0
POINTS = (0, 2, 8)
BASE_ROWS = ('A0', 'A0FIX', 'FROZEN', 'T-PLATT', 'CLIMRANK')


def base_dir(quick):
    return OO + ('/sys_quick' if quick else '/sys')


def sys4(w, seed, item):
    """systematic sampling of K4 indices, same rng recipe as cmr.systematic"""
    rng = np.random.default_rng([seed, zlib.crc32(item.encode())])
    u = (rng.uniform() + np.arange(K4)) / K4
    return np.minimum(np.searchsorted(np.cumsum(w / w.sum()), u), len(w) - 1)


def gate(point, out):
    its, rows = E.features('A0FIX', point)
    coefs = E.crossfit(rows)
    nested = {}
    for fo in range(5):
        sub = [copy.deepcopy(r) for r in rows if r['fold'] != fo]
        for r in sub:
            for k in ('p_star', 'pf_star', 'p_platt', 'pf_platt'):
                r.pop(k, None)
        E.crossfit(sub)
        assert not any(r['fold'] == fo for r in sub)
        nested[fo] = {(r['scene'], r['object']): (r['p_star'], r['pf_star']) for r in sub}
    chk = None
    ref = OO + '/T2/egb/features_A0FIX_p%d.json' % point            # existing EGB-F features: consistency check only
    if os.path.exists(ref):
        R = json.load(open(ref))
        assert R['set_hash'] == E.set_hash(its)
        m = {(r['scene'], r['object']): r for r in R['rows']}
        chk = max(max(abs(m[(r['scene'], r['object'])]['p_star'] - r['p_star']), abs(m[(r['scene'], r['object'])]['pf_star'] - r['pf_star']))
                  for r in rows)
    json.dump(dict(teacher='A0FIX', point=point, set_hash=E.set_hash(its), n_pins=len(rows), coefs=coefs, rows=rows,
                   nested={str(fo): {'%s|%d' % k: v for k, v in nested[fo].items()} for fo in nested},
                   max_abs_diff_vs_T2_egb_features_A0FIX=chk, folds_file=E.FOLDS),
              open(out + '/features_A0FIX_p%d.json' % point, 'w'), indent=0)
    print('gate p%d pins %d, max |p* - existing EGB-F p*| = %s' % (point, len(rows), chk), flush=True)
    return its, rows, nested


def run_point(point, quick):
    t0 = time.time()
    B = base_dir(quick)
    os.makedirs(B, exist_ok=True)
    its, rows, nested = gate(point, B)
    fold = {r['scene']: r['fold'] for r in rows}
    scenes = sorted(fold)
    if quick:
        scenes = [s for f in range(5) for s in [x for x in scenes if fold[x] == f][:2]]
    rs = {s: [r for r in rows if r['scene'] == s] for s in scenes}
    D, ES_out, ES_nest = {}, {}, {}
    for s in scenes:
        d = C.prep_item(its[s], rs[s], 'A0FIX')
        src = np.load(its[s]['A0FIX'])
        assert np.array_equal(d['P'][:N], src['position']) and np.array_equal(d['Q'][:N], src['quaternion'])
        D[s] = d
        for fo in range(5):
            if fo == fold[s]:
                continue
            tn = [nested[fo][(s, r['object'])] for r in rs[s]]
            dn = dict(d, t=np.array([x[0] for x in tn] + [x[1] for x in tn]))
            for vi, (eps, rho) in enumerate(C.GRID):
                ES_nest[(vi, fo, s)] = C.es_of(dn, C.weights_for(dn, eps, rho)[0], 0)
        for vi, (eps, rho) in enumerate(C.GRID):
            ES_out[(vi, s)] = C.es_of(d, C.weights_for(d, eps, rho)[0], 0)
    print('p%d ES done, %d recordings, %.0fs' % (point, len(scenes), time.time() - t0), flush=True)
    choice, table = {}, {}
    for fo in range(5):
        other = [s for s in scenes if fold[s] != fo]
        assert other and not any(fold[s] == fo for s in other)
        m = [float(np.mean([ES_nest[(vi, fo, s)] for s in other])) for vi in range(len(C.GRID))]
        choice[fo] = int(np.argmin(m))
        table[fo] = m
    ident = {s: C.es_of(D[s], np.concatenate([D[s]['w'], [0.0]]), 0) for s in scenes}     # A0FIX's own weights, for the log
    json.dump(dict(point=point, quick=quick, grid=C.GRID, choice={str(f): v for f, v in choice.items()},
                   mean_es_other_folds_nested=table, es_out={'%d|%s' % k: v for k, v in ES_out.items()},
                   mean_es_identity_A0FIX=float(np.mean(list(ident.values()))), seconds=time.time() - t0),
              open(B + '/select_p%d.json' % point, 'w'), indent=0)
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for vi, (eps, rho) in enumerate(C.GRID):
            fh.write(json.dumps(dict(time=time.strftime('%F %T'), method='SYS-A', teacher='A0FIX', point=point, variant=vi, eps=eps, rho=rho,
                                     quick=quick, n_rec=len(scenes), mean_es_all=float(np.mean([ES_out[(vi, s)] for s in scenes])),
                                     mean_es_other_folds_nested=[table[fo][vi] for fo in range(5)],
                                     chosen_for_folds=[fo for fo in range(5) if choice[fo] == vi],
                                     source='code/sys_belief.py')) + '\n')
    print('p%d choice per fold' % point, {fo: C.GRID[v] for fo, v in choice.items()}, flush=True)
    for sub in ('belief', 'naive'):
        os.makedirs(B + '/%s/p%d' % (sub, point), exist_ok=True)
    cur = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))
    meta = {(o['scene'], o['object']): o for o in cur['pins'] if o['method'] == 'FROZEN'}
    floor = H.d_floor()
    pins, log = [], {}
    for s in scenes:
        d = D[s]; vi = choice[fold[s]]; eps, rho = C.GRID[vi]
        w, _ = C.weights_for(d, eps, rho)
        item = d['item']
        np.savez(B + '/belief/p%d/%s.npz' % (point, item), position=d['P'], quaternion=d['Q'], weight=w)
        wa = w[:N] / w[:N].sum()
        ia = sys4(wa, SEED, item)
        Pa, Qa = d['P'][ia], d['Q'][ia]
        np.savez(B + '/belief/p%d/%s_K4.npz' % (point, item), position=Pa, quaternion=Qa, member_index=ia, weight=np.full(K4, 1.0 / K4))
        a0 = np.load(its[s]['A0'])
        w0 = np.asarray(a0['weight'], float); w0 = w0 / w0.sum()
        i0 = sys4(w0, SEED, item)
        Pn, Qn = np.asarray(a0['position'])[i0], np.asarray(a0['quaternion'])[i0]
        np.savez(B + '/naive/p%d/%s_K4.npz' % (point, item), position=Pn, quaternion=Qn, member_index=i0, weight=np.full(K4, 1.0 / K4))
        truth = dict(np.load(its[s]['sealed']))
        for name, fc in (('SYS-A', dict(position=d['P'], quaternion=d['Q'], weight=w)),
                         ('SYS-A-K4', dict(position=Pa, quaternion=Qa, weight=np.full(K4, 1.0 / K4))),
                         ('NAIVE-K4', dict(position=Pn, quaternion=Qn, weight=np.full(K4, 1.0 / K4)))):
            for r in H.score_item(fc, truth, floor):
                if r['role'] != 2:
                    continue
                m = meta[(s, r['object'])]
                assert m['outcome'] == r['outcome'] and m['fell'] == r['fell']
                pins.append(dict(method=name, scene=s, object=r['object'], outcome=r['outcome'], fell=r['fell'], brier=r['brier'],
                                 brier_fell=r['brier_fell'], covered=r['covered'], split=m['split'], **{'class': m['class']},
                                 p=r['p'], p_fell=r['p_fell']))
        sh = w @ d['A'] if d['A'].shape[1] else np.zeros(0)
        nk = d['A'].shape[1] // 2
        w0e = np.concatenate([(1 - eps) * d['w'], [eps]])
        log[item] = dict(scene=s, fold=fold[s], variant=vi, eps=eps, rho=rho, w_persistence=float(w[-1]), ess=float(1 / np.sum(w ** 2)),
                         kl=float(np.sum(w * np.log(np.maximum(w, 1e-300) / np.maximum(w0e, 1e-300)))),
                         max_abs_share_minus_gate_moved=float(np.abs(sh[:nk] - d['t'][:nk]).max()) if nk else 0.0,
                         max_abs_share_minus_gate_fell=float(np.abs(sh[nk:] - d['t'][nk:]).max()) if nk else 0.0,
                         persistence_pose_fallbacks=d['n_fallback'], k4_members=ia.tolist(), naive_members=i0.tolist(),
                         k4_distinct=int(len(set(ia.tolist()))), naive_distinct=int(len(set(i0.tolist()))))
    json.dump(dict(point=point, quick=quick, seed=SEED, set_hash=E.set_hash(its), n_rec=len(scenes), items=log),
              open(B + '/belief/p%d/_sys_log.json' % point, 'w'), indent=0)
    added = {n: sum(1 for o in pins if o['method'] == n) for n in ('SYS-A', 'SYS-A-K4', 'NAIVE-K4')}
    json.dump(dict(point=point, set_hash=E.set_hash(its), quick=quick, added=added, pins=pins), open(B + '/pins_sys_p%d.json' % point, 'w'))
    print('p%d FINISHED pins %s, %.0fs' % (point, added, time.time() - t0), flush=True)


# ------------------------------------------------------------------------------------------------- table
def counts(pl):
    y = np.array([o['outcome'] for o in pl]); p = np.array([o['p'] for o in pl])
    c = p >= 0.5
    return np.array([np.mean([o['brier'] for o in pl]), np.mean([o['brier_fell'] for o in pl]),
                     np.sum(c & (y == 1)), np.sum(y == 1), np.sum(c & (y == 0)), np.sum(y == 0)], float)


def stats(M, idx=None):
    """M (S, 6) per-recording [brier, brier_fell, hits, n_moved, fa, n_stayed] -> (bm, bf, hit, fa) (vectorised over resamples)"""
    if idx is None:
        X = M[None]
    else:
        X = M[idx]
    bm, bf = X[..., 0].mean(-1), X[..., 1].mean(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        hr = X[..., 2].sum(-1) / X[..., 3].sum(-1)
        fa = X[..., 4].sum(-1) / X[..., 5].sum(-1)
    return np.stack([bm, bf, hr, fa], -1)


def run_table(quick):
    B = base_dir(quick)
    lines = ['point,subset,row,n_pins,n_rec,brier_moved,brier_fell,hit_rate,false_alarm_rate,diff_of,'
             'd_brier_moved,lo,hi,d_brier_fell,lo,hi,d_hit,lo,hi,d_fa,lo,hi']
    for k in POINTS:
        P1 = json.load(open(B + '/pins_sys_p%d.json' % k))
        P0 = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))
        G = json.load(open(B + '/features_A0FIX_p%d.json' % k))
        seen = {(r['scene'], r['object']): r['s'] for r in G['rows']}
        scenes = sorted({o['scene'] for o in P1['pins']})
        by = {}
        for o in P1['pins'] + [o for o in P0['pins'] if o['method'] in BASE_ROWS and o['scene'] in set(scenes)]:
            by.setdefault(o['method'], {}).setdefault(o['scene'], []).append(o)
        rows = ['SYS-A', 'SYS-A-K4', 'NAIVE-K4'] + list(BASE_ROWS)
        for subset in ('all', 'not_seen_moving'):
            keep = (lambda o: True) if subset == 'all' else (lambda o: seen[(o['scene'], o['object'])] == 'survivor')
            Sx = [s for s in scenes if any(keep(o) for o in by['SYS-A'][s])]
            Mt = {}
            for rname in rows:
                Mt[rname] = np.array([counts(sorted([o for o in by[rname][s] if keep(o)], key=lambda o: o['object'])) for s in Sx])
                assert np.array_equal(Mt[rname][:, 3], Mt['SYS-A'][:, 3]), rname     # same pins, same outcomes
            idx = np.random.default_rng(0).integers(0, len(Sx), size=(10000, len(Sx)))
            npins = int(Mt['SYS-A'][:, 3].sum() + Mt['SYS-A'][:, 5].sum())
            for rname in rows:
                pt = stats(Mt[rname])[0]
                comps = [('SYS-A', rname)] if rname != 'SYS-A' else [None]
                if rname in ('NAIVE-K4', 'A0'):
                    comps.append(('SYS-A-K4', rname))
                for cmp in comps:
                    cell = '%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f' % (k, subset, rname, npins, len(Sx), *pt)
                    if cmp is None:
                        lines.append(cell + ',,' + ',' * 11)
                        continue
                    dpt = stats(Mt[cmp[0]])[0] - pt
                    bs = stats(Mt[cmp[0]], idx) - stats(Mt[cmp[1]], idx)
                    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
                    cell += ',%s - %s' % cmp
                    for j in range(4):
                        cell += ',%+.4f,%+.4f,%+.4f' % (dpt[j], lo[j], hi[j])
                    lines.append(cell)
    out = (B + '/sys_belief_quick.csv') if quick else (OO + '/tables/sys_belief.csv')
    open(out, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, choices=list(POINTS)); ap.add_argument('--table', action='store_true')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    if a.table:
        run_table(a.quick)
    else:
        run_point(a.point, a.quick)


if __name__ == '__main__':
    main()
