"""TSEL — METHOD_RULES.md entry M2 (written 2026-12-09 21:30 ET before any T1 unit had finished).
Per point and held-out layout fold: choose (teacher, option) with the lowest mean energy score (seed 0) over the OTHER 4 folds.
Teachers: A0 and the complete T1 variants (A0N4000, A0FIX, A0FPS16, A0FPS20) at that point. Options: identity (the teacher's own
weights) or M1's reweighting (persistence member + exponential tilting toward EGB's cross-fitted A0 marginals; 9 (eps, rho)).
Output N 1000 equal-weight members by seeded systematic resampling, seeds 0, 1, 2.
  python tsel.py --point 0|2|8 [--candidates A0,A0N4000,...] [--quick]
Output: T2/tsel/TSEL_s<seed>/p<k>/<item>.npz + _tsel_log.json; T2/tsel/select_p<k>.json; one line per variant in
logs/method_variants.jsonl. --quick: 2 recordings per fold, candidates A0 and STEPB2M as stand-ins (mechanics test only),
output to T2/tsel_quick. CPU only, single process; reads TRAIN only (items_for asserts '/train/').
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402

OO = E.OO
N = E.N
CANDS = ['A0', 'A0N4000', 'A0FIX', 'A0FPS16', 'A0FPS20']
OPTIONS = [('identity', None, None)] + [('cmr', e, r) for e, r in C.GRID]


def teacher_path(it, M, point):
    if M in ('A0', 'STEPB2M'):
        return it[M]
    return OO + '/T1/rows/%s/p%d/%s.npz' % (M, point, it['item'])


def complete(M, point):
    return M in ('A0', 'STEPB2M') or os.path.exists(OO + '/T1/rows/%s/p%d/COMPLETE' % (M, point))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, required=True, choices=[0, 2, 8]); ap.add_argument('--candidates', default=','.join(CANDS))
    ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    F = json.load(open(OO + '/T2/egb/features_A0_p%d.json' % a.point))      # targets: cross-fitted A0 marginals (as M1's CMR-T)
    rows = F['rows']
    its = E.items_for(a.point)
    assert F['set_hash'] == E.set_hash(its)
    fold = {r['scene']: r['fold'] for r in rows}
    scenes = sorted(fold)
    cands = ['A0', 'STEPB2M'] if a.quick else [m for m in a.candidates.split(',') if complete(m, a.point)]
    if a.quick:
        scenes = [s for f in range(5) for s in [x for x in scenes if fold[x] == f][:2]]
    base = OO + ('/T2/tsel_quick' if a.quick else '/T2/tsel')
    os.makedirs(base, exist_ok=True)
    if len(cands) < 2:
        json.dump(dict(point=a.point, verdict='INCONCLUSIVE: fewer than 2 complete candidate teachers', candidates=cands),
                  open(base + '/select_p%d.json' % a.point, 'w'), indent=1)
        print('INCONCLUSIVE at p%d: candidates' % a.point, cands); return
    print('p%d candidates %s, %d recordings' % (a.point, cands, len(scenes)), flush=True)
    ES, W, D = {}, {}, {}
    for M in cands:
        for s in scenes:
            it = dict(its[s]); it[M] = teacher_path(its[s], M, a.point)
            d = C.prep_item(it, [r for r in rows if r['scene'] == s], M)
            D[(M, s)] = d
            for oi, (kind, eps, rho) in enumerate(OPTIONS):
                if kind == 'identity':
                    w = np.concatenate([d['w'], [0.0]])                  # persistence member present with weight 0
                else:
                    w, _ = C.weights_for(d, eps, rho)
                W[(M, oi, s)] = w
                ES[(M, oi, s)] = C.es_of(d, w, 0)
        print(M, 'done %.0fs' % (time.time() - t0), flush=True)
    keys = [(M, oi) for M in cands for oi in range(len(OPTIONS))]
    choice, table = {}, {}
    for fo in sorted(set(fold[s] for s in scenes)):
        other = [s for s in scenes if fold[s] != fo]
        assert other and not any(fold[s] == fo for s in other)          # guard: a choice never sees its own fold
        m = {k: float(np.mean([ES[(k[0], k[1], s)] for s in other])) for k in keys}
        choice[fo] = min(m, key=m.get)
        table[fo] = {'%s|%d' % k: v for k, v in m.items()}
    json.dump(dict(point=a.point, candidates=cands, options=OPTIONS, choice={str(f): list(v) for f, v in choice.items()},
                   mean_es_other_folds=table, seconds=time.time() - t0), open(base + '/select_p%d.json' % a.point, 'w'), indent=0)
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for k in keys:
            fh.write(json.dumps(dict(time=time.strftime('%F %T'), method='M2 TSEL', point=a.point, teacher=k[0], option=OPTIONS[k[1]],
                                     quick=a.quick, mean_es_all=float(np.mean([ES[(k[0], k[1], s)] for s in scenes])),
                                     chosen_for_folds=[f for f in choice if choice[f] == k])) + '\n')
    for seed in [int(x) for x in a.seeds.split(',')]:
        out = base + '/TSEL_s%d/p%d' % (seed, a.point)
        os.makedirs(out, exist_ok=True)
        log = {}
        for s in scenes:
            M, oi = choice[fold[s]]
            d, w = D[(M, s)], W[(M, oi, s)]
            idx = C.systematic(w, seed, d['item'])
            np.savez(out + '/' + d['item'] + '.npz', position=d['P'][idx], quaternion=d['Q'][idx], weight=np.full(N, 1.0 / N))
            log[d['item']] = dict(teacher=M, option=OPTIONS[oi], w_persistence=float(w[-1]), ess=float(1 / np.sum(w ** 2)),
                                  n_resampled_persistence=int(np.sum(idx == len(w) - 1)), members=len(w) - 1)
        guard = dict(set_hash=E.set_hash(its), items=len(log), teachers=sorted({v['teacher'] for v in log.values()}))
        json.dump(dict(point=a.point, seed=seed, guard=guard, items=log), open(out + '/_tsel_log.json', 'w'), indent=0)
        print('seed', seed, guard, '%.0fs' % (time.time() - t0), flush=True)
    print('FINISHED')


if __name__ == '__main__':
    main()
