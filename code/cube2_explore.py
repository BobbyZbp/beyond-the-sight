"""CUBE PORT 2: outcome-blind look-only survey (who does the hand drive? object sizes). Reads look frames t_turn..t_turn+2 only
(cube2_lib.look). Writes cube/port2/explore_look.json. No pose after the look is read."""
import sys

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cube2_lib as C  # noqa: E402


def main():
    rows = []
    for s in C.recordings(2):
        g = C.look(s, 2)
        P, V, role = g['position'], g['valid'], g['role']
        m = int(np.where(role == 1)[0][0])
        objs = []
        for k in range(len(role)):
            ok = np.where(V[:, k])[0]
            disp = float(np.linalg.norm(P[ok[-1], k] - P[ok[0], k])) if len(ok) >= 2 else None
            d_m = float(np.linalg.norm(P[ok[0], k] - P[0, m])) if len(ok) and V[0, m] else None
            objs.append(dict(id=int(g['object_ids'][k]), type=g['types'][k], role=int(role[k]), size=[round(x, 3) for x in g['size_m'][k]],
                             n_g=g['n_gaussians'][k], look_disp_mm=None if disp is None else round(1000 * disp, 1),
                             dist_to_mover_mm=None if d_m is None else round(1000 * d_m, 1)))
        rows.append(dict(scene=s, mover=int(g['object_ids'][m]), n_obj=len(role), frames_left=g['frames_left'], objects=objs))
    C.jdump(rows, C.P2 + '/explore_look.json')
    # summary
    mt = [r for r in rows]
    big = lambda o: max(o['size']) > 0.12
    print('recordings', len(rows))
    print('mover type', {t: sum(1 for r in rows for o in r['objects'] if o['role'] == 1 and o['type'] == t) for t in ('cube', 'other', 'unknown')})
    print('mover longest size: median %.3f, max %.3f' % (np.median([max(o['size']) for r in rows for o in r['objects'] if o['role'] == 1]),
                                                       np.max([max(o['size']) for r in rows for o in r['objects'] if o['role'] == 1])))
    print('recordings with an "other" object', sum(any(o['type'] == 'other' for o in r['objects']) for r in rows))
    print('recordings with a non-mover box longer than 12 cm', sum(any(big(o) and o['role'] == 2 for o in r['objects']) for r in rows))
    md = [o['look_disp_mm'] for r in rows for o in r['objects'] if o['role'] == 1 and o['look_disp_mm'] is not None]
    print('mover look displacement mm: median %.1f, p10 %.1f, p90 %.1f' % tuple(np.percentile(md, [50, 10, 90])))
    od = [o['look_disp_mm'] for r in rows for o in r['objects'] if o['type'] == 'other' and o['look_disp_mm'] is not None]
    if od:
        print('other look displacement mm: median %.1f, p10 %.1f, p90 %.1f, n %d' % (*np.percentile(od, [50, 10, 90]), len(od)))
    cs = np.array([sorted(o['size'], reverse=True) for r in rows for o in r['objects'] if o['role'] == 2])
    print('cube size_m sorted (median, p10, p90):', np.round(np.percentile(cs, [50, 10, 90], axis=0), 3).tolist())
    print('cube longest > 0.12 m:', int((cs[:, 0] > 0.12).sum()), 'of', len(cs))


if __name__ == '__main__':
    main()
