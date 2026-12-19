"""cube_stacks rows FROZEN and CLIM on the DEV split (oov2/cube/PROTOCOL.md + amendment A1). Session B, 2026-12-10.
Uses harness.load / roles / outcome / score_item / boot unchanged. Never reads TEST-CUBE (asserted).

    python cube_rows.py            -> oov2/cube/pins_p{0,2,8}.json, oov2/tables/cube_rows.csv
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
CU = OO + '/cube'
POINTS = (0, 2, 8)


def dev_and_folds():
    dev = [l.strip() for l in open(CU + '/split_dev.txt') if l.strip()]
    test = set(l.strip() for l in open(CU + '/split_test_SEALED.txt') if l.strip())
    assert not (set(dev) & test)
    blocks = sorted({s for s in dev}, key=lambda s: s)
    # dev blocks of 10 consecutive ids of the POOL; recover them from the pool order
    import json as _j
    pool = sorted(x['scene_id'] for x in map(_j.loads, open(H.ROOT + '/index.jsonl'))
                  if x['scenario'] == 'cube_stacks' and x['split'] == 'train' and not x['official_skip'])
    pblocks = [pool[i:i + 10] for i in range(0, len(pool), 10)]
    devb = [b for b in pblocks if b[0] in dev]
    assert all(all(s in dev for s in b) for b in devb) and sum(len(b) for b in devb) == len(dev)
    fold = {s: i % 5 for i, b in enumerate(devb) for s in b}
    return dev, fold, test


def items(point, dev, test):
    tt = {r['scene']: r for r in json.load(open(CU + '/tturn_dev.json'))['rows']}
    out = []
    for s in dev:
        assert s not in test
        r = tt[s]
        if r['excluded'] is not None or r['t_turn_index'] is None:
            continue
        meta, z = H.load(s)
        t = int(r['t_turn_index']); T = len(meta['frames']) - 1
        if t + point >= T:
            continue
        role = H.roles(meta, z)
        P, Q, V = z['position'], z['quaternion'], z['valid'].astype(bool)
        truth = dict(role=role, object_ids=z['object_ids'], turn_valid=V[t], return_valid=V[T],
                     turn_position=P[t], turn_quaternion=Q[t], return_position=P[T], return_quaternion=Q[T])
        look = range(t, t + point + 1)
        vis, visfell, last_p, last_q = {}, {}, P[t].copy(), Q[t].copy()
        for k in range(len(role)):
            vk, vf = False, False
            for i in look:
                if not V[i, k]:
                    continue
                last_p[k], last_q[k] = P[i, k], Q[i, k]
                if i > t:
                    y, _, tl = H.outcome(P[t, k], Q[t, k], P[i, k], Q[i, k])
                    vk = vk or bool(y); vf = vf or bool(tl > H.TILT_DEG)
            vis[k], visfell[k] = vk, vf
        out.append(dict(scene=s, t=t, T=T, truth=truth, vis=vis, visfell=visfell,
                        frozen=dict(position=last_p[None], quaternion=last_q[None], weight=np.ones(1))))
    return out


def main():
    dev, fold, test = dev_and_folds()
    floor = 0.0
    try:
        floor = H.d_floor()
    except Exception:
        floor = 0.0
    rows_csv = ['point,split,method,metric,n_rec,n_cubes,mean,lo,hi,base_rate']
    for point in POINTS:
        its = items(point, dev, test)
        recs = []
        for it in its:
            for r in H.score_item(it['frozen'], it['truth'], floor):
                k = [int(x) for x in it['truth']['object_ids']].index(r['object'])
                if r['role'] != 2:
                    continue
                recs.append(dict(scene=it['scene'], fold=fold[it['scene']], object=r['object'],
                                 split='visible' if it['vis'][k] else 'undecided', visfell=it['visfell'][k],
                                 outcome=r['outcome'], fell=r['fell'], p_frozen=r['p'], p_fell_frozen=r['p_fell']))
        for r in recs:            # CLIM, cross-fitted over the 5 folds
            oth = [x for x in recs if x['fold'] != r['fold']]
            und = [x for x in oth if x['split'] == 'undecided']
            nvf = [x for x in oth if not x['visfell']]
            r['p_clim'] = 1.0 if r['split'] == 'visible' else float(np.mean([x['outcome'] for x in und])) if und else 0.0
            r['p_fell_clim'] = 1.0 if r['visfell'] else float(np.mean([x['fell'] for x in nvf])) if nvf else 0.0
        json.dump(recs, open(CU + '/pins_p%d.json' % point, 'w'), indent=0)
        for split in ('all', 'undecided', 'visible'):
            sub = [r for r in recs if split == 'all' or r['split'] == split]
            scenes = sorted({r['scene'] for r in sub})
            if not scenes:
                continue
            base = float(np.mean([r['outcome'] for r in sub]))
            for metric, y, pk in (('moved', 'outcome', 'p_%s'), ('fell', 'fell', 'p_fell_%s')):
                per = {}
                for m in ('frozen', 'clim'):
                    per[m] = np.array([np.mean([(r[pk % m] - r[y]) ** 2 for r in sub if r['scene'] == s]) for s in scenes])
                    bs = H.boot(per[m])
                    rows_csv.append('%d,%s,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f' % (point, split, m.upper(), metric, len(scenes), len(sub),
                                    per[m].mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975), base if metric == 'moved' else float(np.mean([r['fell'] for r in sub]))))
                d = per['frozen'] - per['clim']; bs = H.boot(d)
                rows_csv.append('%d,%s,FROZEN-CLIM,%s,%d,%d,%.4f,%.4f,%.4f,' % (point, split, metric, len(scenes), len(sub),
                                d.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)))
        print('point', point, 'recordings', len(its), 'cubes', len(recs), flush=True)
    open(OO + '/tables/cube_rows.csv', 'w').write('\n'.join(rows_csv) + '\n')
    print('\n'.join(rows_csv))


if __name__ == '__main__':
    main()
