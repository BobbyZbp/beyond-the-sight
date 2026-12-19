"""CUBE PORT 2: the mover-motion prior after the look (C64 (2): the ONLY part learned from cube recordings after the look; cross-
fitted by cube fold). Parametrisation fixed before it was computed: the EMPIRICAL post-look path of the mover in the push frame.

    python cube2_prior.py --points 0,2,8      -> cube/port2/mover_prior_p<k>.json

Per usable DEV recording at +k (cube2_lib.mover_after_look, the one reader of poses after the look; MOVER ONLY, never a cube):
  push frame   e1 = horizontal direction of the mover's look displacement (first -> last valid look frame; at +0, where the look is
               one frame, the direction from the mover to the nearest cube at t_turn is used instead and the path starts at t_turn),
               e2 = up x e1, up = the camera-plane normal (as cube2_model).
  path         a(t), b(t) = mover displacement from its look-end pose along e1 / e2 at every annotated frame up to t_return
               (t = frames / 30 fps); invalid frames linearly interpolated; vertical motion dropped (the model's mover stays level).
  +0 only      v_turn = the mover's velocity over its first two annotated frames, in the frame (e1 = direction to the nearest cube)
               -> (speed along e1, speed along e2); stored for the +0 prior (NOT run in phase 1).
A recording of fold f draws its donors from the recordings of the OTHER folds only (cube2_model.CubeFilter2.donors; uniform
over donors, chosen by the particle coordinate u[7 + mover]). After a donor's last annotated frame the hand holds still.
Nothing is printed about the paths' lengths (no summary of post-look motion is looked at in phase 1).
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cube2_lib as C  # noqa: E402


def up_of(w2c, p):
    cams = np.array([np.linalg.inv(w)[:3, 3] for w in np.asarray(w2c, float)])
    cc = cams.mean(0); up = np.linalg.svd(cams - cc)[2][-1]
    return up * np.sign((cc - p) @ up)


def path_of(s, k):
    d = C.mover_after_look(s, k)
    Pl, Vl = d['look_P'], d['look_V']
    okl = np.where(Vl)[0]
    up = up_of(d['w2c'], Pl[okl[0]])
    if k > 0 and len(okl) >= 2:
        h = Pl[okl[-1]] - Pl[okl[0]]
        why = 'look displacement'
    else:
        g = C.look(s, 0)                                  # look-start poses only (t_turn), to find the nearest cube
        m = int(np.where(g['role'] == 1)[0][0])
        cubes = [j for j in range(len(g['role'])) if g['role'][j] == 2 and g['valid'][0, j]]
        dj = [np.linalg.norm(g['position'][0, j] - g['position'][0, m]) for j in cubes]
        h = g['position'][0, cubes[int(np.argmin(dj))]] - g['position'][0, m]
        why = 'direction to the nearest cube'
    h = h - (h @ up) * up
    e1 = h / max(np.linalg.norm(h), 1e-9); e2 = np.cross(up, e1)
    P, V, fr = d['P'], d['V'], d['frames']
    t = (fr - fr[0]) / C.FPS
    ok = np.where(V)[0]
    if len(ok) == 0:
        return None
    X = np.stack([np.interp(np.arange(len(P)), ok, P[ok, i]) for i in range(3)], 1)
    X = X - X[0] if V[0] else X - Pl[okl[-1]]
    out = dict(t=t.tolist(), a=(X @ e1).tolist(), b=(X @ e2).tolist(), frame_rule=why)
    if k == 0:
        vv = (P[ok[1]] - P[ok[0]]) * C.FPS / (fr[ok[1]] - fr[ok[0]]) if len(ok) >= 2 else np.zeros(3)
        out['v_turn'] = [float(vv @ e1), float(vv @ e2)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', default='0,2,8')
    a = ap.parse_args()
    fo = C.folds()
    for k in [int(x) for x in a.points.split(',')]:
        rec = {}
        for s in C.recordings(k):
            p = path_of(s, k)
            if p is not None:
                p['fold'] = fo[s]
                rec[s] = p
        C.jdump(dict(point=k, fps_assumed=C.FPS, rule=__doc__.split('\n\n')[1], recordings=rec), C.P2 + '/mover_prior_p%d.json' % k)
        print('+%d: donor paths from %d recordings (folds %s)' % (k, len(rec), sorted({v['fold'] for v in rec.values()})), flush=True)


def donors_for(prior, scene, fold):
    """the donor list for a recording of `fold` (other folds only), in a fixed order (sorted scene ids)"""
    out = []
    for s in sorted(prior['recordings']):
        p = prior['recordings'][s]
        if p['fold'] == fold or s == scene:
            continue
        out.append(dict(t=np.asarray(p['t']), a=np.asarray(p['a']), b=np.asarray(p['b']), scene=s))
    return out


if __name__ == '__main__':
    main()
