"""CUBE PORT 2 acceptance check (i) REST DRIFT, outcome-blind (C64 (2) (i)). Reads the look only (cube2_lib.look) and the frame
number of t_return. One process.

    python cube2_accept.py drift --points 2,8 [--limit N]     -> cube/port2/accept_drift_p<k>.json + printed table

Per usable recording: the box world of cube2_model.build at the look start, every cause at the prior centre (u = 0.5: friction .55,
restitution .30, rolling .001; mover offset 0, v0 = 0), rolled for the look-away duration (look start -> t_return, 30 fps assumed).
A cube "drifts" if its box centre moves > 2 cm from its built start pose. Variants (all reported; the BAR is variant A):
  A removed      the mover removed (the literal C64 reading), all boxes awake, no model error            <- BAR
  B removed+err  as A, plus A0's model error at the look end (friction / restitution offsets, cluster jitter; seed 0)
  C held         the mover kept, held at its look-start pose (v = 0), awake
  D asleep       as A with resting boxes asleep until touched (Bullet sleeping)
Classes of a drifting cube (port 1's): residual pair (in a pair still > 1 mm after the overlap rule), above mover (> 2 cm above the
mover and < 5 cm across), free fall (sinks > 3 cm in the first 0.1 s), other. Also: snap = distance from the observed centroid to
the built box centre (the geometry change itself, reported apart).
"""
import argparse
import json
import resource
import sys
import time

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cube2_lib as C  # noqa: E402
import cube2_model as M  # noqa: E402

FM = M.FM


def one(s, k):
    t0 = time.time()
    g = C.look(s, k)
    res, why = M.build(g)
    if res is None:
        return dict(scene=s, status=why)
    scene, obs, info = res
    sc0 = FM._scene_at(scene, obs, 0)
    K = len(sc0['bodies'])
    c = FM.u_to_causes(np.full(7 + K, 0.5), K, np.zeros(2)); c['dx'] = c['dy'] = 0.0; c['v0'] = np.zeros(2)
    t_ret = float(g['t_return_s']); t_look = float(g['times_s'][-1])
    times = np.array([0.0, min(0.1, t_ret), t_ret])
    bod = sc0['bodies']
    mvj = [j for j, b in enumerate(bod) if b['role'] == 'mover'][0]
    cubes = [j for j, b in enumerate(bod) if b['kind'] == 2]
    resid = set()
    for i_, j_, _ in info['residual_pairs']:
        resid.update((i_, j_))
    out = dict(scene=s, status='ok', n_cubes=len(cubes), t_return_s=round(t_ret, 3), t_look_s=round(t_look, 3),
               residual_pairs=info['residual_pairs'], n_shrunk=len(info['shrunk']), shifted=info['shifted'],
               snap_mm={str(b['object_id']): info['snap_mm'][b['object_id']] for b in bod if b['kind'] == 2},
               heights_mm={str(b['object_id']): info['heights_mm'][b['object_id']] for b in bod if b['kind'] == 2},
               support={str(k_): v for k_, v in info['support'].items()}, variants={})
    for name, mode, err, sleep in (('A_removed', 'removed', False, False), ('B_removed_err', 'removed', True, False),
                                   ('C_held', 'held', False, False), ('D_asleep', 'removed', False, True)):
        M.SLEEP = sleep
        F = M.CubeFilter2(donors=None, t_look_end=t_look)
        F.mover_mode = mode
        sw = None
        if err:
            rng = np.random.default_rng(M.SEED + 1)
            sw = (t_look, F.model_error(c, rng, M.sigma_of(scene, 1)[0], K, sc0))
        P, Q = F._run(sc0, c, times, switch=sw)
        pb_disc(F)
        d = np.linalg.norm(P[-1] - P[0], axis=1)
        tilt = np.array([FM._tilt_deg(Q[0, j], Q[-1, j]) if np.isfinite(Q[0, j]).all() else 0.0 for j in range(K)])
        cat = {'residual_pair': 0, 'above_mover': 0, 'free_fall': 0, 'other': 0, 'no_support_seen': 0, 'partial_support': 0}
        drift = []
        for j in cubes:
            if d[j] <= 0.02:
                continue
            drift.append(bod[j]['object_id'])
            dp = np.asarray(bod[j]['position']) - np.asarray(bod[mvj]['position'])
            sup = str(info['support'][bod[j]['object_id']])
            if bod[j]['object_id'] in resid:
                cat['residual_pair'] += 1
            elif sup == 'air':
                cat['no_support_seen'] += 1
            elif sup.startswith('partial'):
                cat['partial_support'] += 1
            elif dp[2] > 0.02 and np.linalg.norm(dp[:2]) < 0.05:
                cat['above_mover'] += 1
            elif P[0, j, 2] - P[1, j, 2] > 0.03:
                cat['free_fall'] += 1
            else:
                cat['other'] += 1
        rest = [j for j in cubes if not bod[j]['seen_moving']]
        cat_r = {key: 0 for key in cat}
        for j in rest:
            if bod[j]['object_id'] in drift:
                pass
        out['variants'][name] = dict(n_drift2cm=len(drift), drift_ids=drift, n_tilt45=int((tilt[cubes] > 45).sum()),
                                     max_drift_mm=round(1000 * float(d[cubes].max()), 1) if cubes else 0.0, cause=cat,
                                     n_rest=len(rest), n_rest_drift2cm=int(sum(d[j] > 0.02 for j in rest)),
                                     rest_drift_ids=[bod[j]['object_id'] for j in rest if d[j] > 0.02])
    M.SLEEP = False
    out['seconds'] = round(time.time() - t0, 2)
    return out


def pb_disc(F):
    try:
        M.pb.disconnect(F.w.cid)
    except Exception:
        pass


def cmd_drift(a):
    for k in [int(x) for x in a.points.split(',')]:
        scenes = C.recordings(k)
        if a.limit:
            scenes = scenes[:a.limit]
        rows = []
        t0 = time.time()
        for s in scenes:
            try:
                r = one(s, k)
            except Exception as e:
                import traceback
                r = dict(scene=s, status='error: %r' % e, tb=traceback.format_exc()[-600:])
            rows.append(r)
            if r['status'] != 'ok':
                print('  not built', s, r['status'], flush=True)
        ok = [r for r in rows if r['status'] == 'ok']
        n = sum(r['n_cubes'] for r in ok)
        summ = dict(point=k, recordings=len(rows), built=len(ok), cubes=n, seconds=round(time.time() - t0, 1),
                    peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
        for v in ('A_removed', 'B_removed_err', 'C_held', 'D_asleep'):
            nd = sum(r['variants'][v]['n_drift2cm'] for r in ok)
            summ[v] = dict(n_drift2cm=nd, share=round(nd / max(n, 1), 4), recordings_with=sum(r['variants'][v]['n_drift2cm'] > 0 for r in ok),
                           tilt45=sum(r['variants'][v]['n_tilt45'] for r in ok),
                           rest_cubes=sum(r['variants'][v]['n_rest'] for r in ok),
                           rest_drift2cm=sum(r['variants'][v]['n_rest_drift2cm'] for r in ok),
                           rest_share=round(sum(r['variants'][v]['n_rest_drift2cm'] for r in ok) / max(1, sum(r['variants'][v]['n_rest'] for r in ok)), 4),
                           cause={c: sum(r['variants'][v]['cause'][c] for r in ok) for c in ok[0]['variants'][v]['cause']})
        sn = np.array([x for r in ok for x in r['snap_mm'].values()])
        hs = np.array([x for r in ok for x in r['heights_mm'].values()])
        summ['snap_mm'] = dict(median=float(np.median(sn)), p90=float(np.percentile(sn, 90)), over20=int((sn > 20).sum())) if len(sn) else {}
        summ['height_mm'] = dict(p10=float(np.percentile(hs, 10)), median=float(np.median(hs)), p90=float(np.percentile(hs, 90))) if len(hs) else {}
        summ['residual_pairs'] = sum(len(r['residual_pairs']) for r in ok)
        summ['recordings_with_residual_pair'] = sum(bool(r['residual_pairs']) for r in ok)
        summ['support_on_box'] = sum(1 for r in ok for v in r['support'].values() if v != 'table')
        if not a.limit:
            C.jdump(dict(summary=summ, rows=rows), C.P2 + '/accept_drift_p%d.json' % k)
        print(json.dumps(summ, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['drift'])
    ap.add_argument('--points', default='2'); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    dict(drift=cmd_drift)[a.cmd](a)


if __name__ == '__main__':
    main()
