"""DK2 addendum 5 (f): why does the scene-memory picture show standing objects that the sampled state moves (V23: 00170 +2,
00159 +0)? Read-only: builds the film exactly as code/t0_batch.py cmd_unit does (same export, same stub, same env) and asks
Film.state which objects it would draw moved, for our method's pick (SYS_A0 sample 0) and for the ground-truth state.
    python dk2_defect.py count            types of the scored objects in all 126 recordings (labels only, no film)
    python dk2_defect.py unit <scene> <p>  per scored object: label type, drawn type, in Film.state, moved by state, drawn shift,
                                           projected end centre inside camera A's image
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'; OO = B + '/oov2'; T0 = OO + '/sys/t0'
sys.path.insert(0, OO + '/code')


def cmd_count():
    pins = json.load(open(OO + '/T3/readout_real.json'))['pins']
    c, odd = {}, []
    for sc, objs in sorted(pins.items()):
        meta = json.load(open('%s/data/gs_physics/converted/%s.json' % (B, sc)))
        ty = {int(o['id']): o['type'] for o in meta['objects']}
        for k in objs:
            t = ty.get(int(k), 'missing'); c[t] = c.get(t, 0) + 1
            if t not in ('pin', 'ball'):
                odd.append((sc.split('/')[-1], int(k), t))
    by_id = {}
    for _, k, _t in odd:
        by_id[k] = by_id.get(k, 0) + 1
    out = dict(scored_objects=sum(c.values()), types=c, not_pin_or_ball=len(odd), not_pin_or_ball_by_object_id=by_id,
               recordings_with_one=len({s for s, _, _ in odd}), list=odd)
    json.dump(out, open(OO + '/demo/dk1/defect_count.json', 'w'), indent=1)
    print({k: v for k, v in out.items() if k != 'list'})


def cmd_unit(sc, p):
    import t0_batch as TB
    p = int(p); it = TB.item_paths(sc, p); short = sc.split('/')[-1]
    rr = json.load(open(OO + '/T3/readout_real.json')); cam, tr = rr['frames'][sc]['camera'], int(rr['frames'][sc]['t_return'])
    scored = sorted(int(k) for k in rr['pins'][sc])
    z = np.load('%s/data/gs_physics/converted/%s.npz' % (B, sc)); oids = [int(o) for o in z['object_ids']]; frames = [int(f) for f in z['frames']]
    P, Q, V = z['position'], z['quaternion'], z['valid']
    ed = Path(T0) / '_export' / ('p%d' % p) / short; assert (ed / 'look' / 'turn.json').exists()
    tt = json.load(open(ed / 'look' / 'turn.json'))['t_turn']
    stub = Path(T0) / '_assets_stub' / ('scene_' + short[-5:]) / '1'; assert (stub / 'asset.json').exists()
    meta = json.load(open('%s/data/gs_physics/converted/%s.json' % (B, sc))); ty0 = {int(o['id']): o['type'] for o in meta['objects']}
    import g2_render_gt as G2R
    G2R.set_env(sc); os.environ['RFR_SM_ASSETS'] = str(stub.parent)
    from rfr.gen3c_bridge import r_film
    F = r_film.Film(str(ed), 'look')
    f = np.load('%s/p%d/%s_K4.npz' % (TB.ROWS['SYS_A0'], p, it['item']))
    i1 = frames.index(tr)
    states = {'ours (pick)': {oids[k]: [*map(float, f['position'][0, k]), *map(float, f['quaternion'][0, k])] for k in range(len(oids))},
              'ground truth': {oids[k]: ([*map(float, P[i1, k]), *map(float, Q[i1, k])] if V[i1, k] else None) for k in range(len(oids))}}
    View = F.M.views[(str(cam), F.M.t_turn)]
    out = dict(scene=sc, point=p, camera=cam, t_turn=tt, t_return=tr, draw_rule=bool(r_film.DRAW_RULE), rows={})
    for name, poses in states.items():
        st = F.state(poses); rows = []
        for k in scored:
            p_end = poses.get(k); ref = F.ref.get(k)
            shift = None if k not in st else float(np.linalg.norm(st[k][:3, 3]))
            inside = None
            if p_end is not None:
                uu, vv, _, _ = View.project(np.asarray([p_end[:3]], float)); inside = bool(0 <= uu[0] < View.w and 0 <= vv[0] < View.h)
            moved_state = None
            if p_end is not None and F.true['pose'][tt].get(k) is not None:
                a = F.true['pose'][tt][k]; moved_state = float(np.linalg.norm(np.asarray(p_end[:3]) - np.asarray(a)[:3, 3]))
                from scipy.spatial.transform import Rotation as R_
                ra = R_.from_matrix(np.asarray(a)[:3, :3]); rb = R_.from_quat(p_end[3:7])
                za, zb = ra.apply([0, 0, 1]), rb.apply([0, 0, 1])
                tilt = float(np.degrees(np.arccos(np.clip(za @ zb, -1, 1))))
            else:
                tilt = None
            rows.append(dict(id=k, label_type=ty0.get(k), drawn_type=F.seq.types.get(k), has_ref=ref is not None, in_state=k in st,
                             drawn_shift_m=None if shift is None else round(shift, 4), end_shift_m=None if moved_state is None else round(moved_state, 4), axis_tilt_deg=None if tilt is None else round(tilt, 1),
                             end_centre_in_image=inside))
        out['rows'][name] = rows
    json.dump(out, open(OO + '/demo/dk1/defect_%s_p%d.json' % (short, p), 'w'), indent=1)
    for name, rows in out['rows'].items():
        print(name)
        for r in rows:
            print('  ', r)


def cmd_tilt(p):
    """all 126 recordings at one point: objects that MOVE by the scoring rule (> 2 cm or > 45 deg) but whose axis tilts < 45 deg,
    i.e. that end standing (slid or leaning), for the real outcome (labels at t_return) and for our method's pick (SYS_A0 sample 0)."""
    import t0_batch as TB
    from scipy.spatial.transform import Rotation as R_
    p = int(p); rr = json.load(open(OO + '/T3/readout_real.json'))

    def mv(a_pos, a_q, b_pos, b_q):
        d = float(np.linalg.norm(np.asarray(b_pos) - np.asarray(a_pos)))
        ra, rb = R_.from_quat(a_q), R_.from_quat(b_q)
        ang = float(np.degrees((rb * ra.inv()).magnitude()))
        tilt = float(np.degrees(np.arccos(np.clip(ra.apply([0, 0, 1]) @ rb.apply([0, 0, 1]), -1, 1))))
        return (d > 0.02 or ang > 45), tilt
    res = {'real': [0, 0], 'ours': [0, 0]}; per = []
    for sc in sorted(rr['pins']):
        it = TB.item_paths(sc, p); g = np.load(it['seen']); tt = int(g['frames'][-1]); tr = int(rr['frames'][sc]['t_return'])
        z = np.load('%s/data/gs_physics/converted/%s.npz' % (B, sc)); oids = [int(o) for o in z['object_ids']]; fr = [int(f) for f in z['frames']]
        P, Q, V = z['position'], z['quaternion'], z['valid']; i0, i1 = fr.index(tt), fr.index(tr)
        f = np.load('%s/p%d/%s_K4.npz' % (TB.ROWS['SYS_A0'], p, it['item']))
        for k in (int(x) for x in rr['pins'][sc]):
            j = oids.index(k)
            if not V[i0, j]:
                continue
            for name, (bp, bq) in (('real', (P[i1, j], Q[i1, j]) if V[i1, j] else (None, None)), ('ours', (f['position'][0, j], f['quaternion'][0, j]))):
                if bp is None:
                    continue
                m, t = mv(P[i0, j], Q[i0, j], bp, bq)
                if m:
                    res[name][0] += 1; res[name][1] += t < 45
                    if t < 45:
                        per.append((sc.split('/')[-1], name, k, round(t, 1)))
    out = dict(point=p, moved_and_ending_upright={k: dict(moved=v[0], tilt_under_45=v[1]) for k, v in res.items()}, list=per)
    json.dump(out, open(OO + '/demo/dk1/defect_tilt_p%d.json' % p, 'w'), indent=1)
    print(out['moved_and_ending_upright'])


if __name__ == '__main__':
    a = sys.argv[1:]
    {'count': lambda: cmd_count(), 'unit': lambda: cmd_unit(a[1], a[2]), 'tilt': lambda: cmd_tilt(a[1])}[a[0]]()
