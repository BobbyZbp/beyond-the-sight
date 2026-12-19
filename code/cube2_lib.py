"""CUBE PORT 2 (task card cards/P2_cube_port2.md, decision.md C64): shared, outcome-blind access to the cube_stacks DEVELOPMENT
recordings. New file; changes nothing existing.

- tripwire(): cb1_lib's audit hook (any open of a path containing 'SEALED' or oov2/TEST raises), installed on import.
- recordings(point): kept DEV recordings usable at +point (t_turn + point < t_return index), from split_dev.txt + tturn_dev.json
  only (never cube_rows.dev_and_folds / items / cube_physics.usable: those open the sealed list).
- folds(): scene -> fold, from the 'fold' field of cube/pins_p2.json (no other field of that file is read here).
- look(scene, point): the LOOK ONLY. The converted npz is opened lazily and every per-frame array is sliced to the look frames
  t_turn .. t_turn + point immediately; of the frames after the look only the frame NUMBER of t_return is kept (needed for the
  look-away duration). No pose after the end of the look leaves this function.
- mover_after_look(scene, point): the ONE place that reads poses after the look: the mover's (role 1) positions from the look end
  to t_return. Used only to fit the cross-fitted mover-motion prior (C64 (2)) on OTHER folds' recordings; never a cube pose.
"""
import json
import os
import sys

import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
CU = OO + '/cube'
P2 = CU + '/port2'
sys.path.insert(0, OO + '/code')
import cb1_lib as L  # noqa: E402

L.tripwire()
sys.path.insert(0, B + '/deps/code/rfr-v2-stage0')
from v3 import harness as H  # noqa: E402

CONV = B + '/data/gs_physics/converted'
FPS = 30.0          # ASSUMED: the converted metadata says fps null ("not stated by the dataset"); camera_meta.json has no
                    # timing; the bowling teacher A0 ran at the same assumed 30 fps on the same converter. Stated, not measured.


def recordings(point):
    kept = L.kept()
    dev = L.dev_list()
    out = []
    for s in dev:
        r = kept.get(s)
        if r is None or r['t_turn_index'] is None:
            continue
        if int(r['t_turn_index']) + point >= nframes(s) - 1:
            continue
        out.append(s)
    return out


_NF = {}


def nframes(s):
    if s not in _NF:
        assert s in set(L.dev_list()), s
        _NF[s] = len(json.load(open('%s/%s.json' % (CONV, s)))['frames'])
    return _NF[s]


def folds():
    return {r['scene']: int(r['fold']) for r in json.load(open(CU + '/pins_p2.json'))}


def look(scene, point):
    assert scene.startswith('cube_stacks/train/') and scene in set(L.dev_list()), scene
    tt = L.kept()[scene]
    t = int(tt['t_turn_index'])
    meta = json.load(open('%s/%s.json' % (CONV, scene)))
    T = len(meta['frames']) - 1
    assert t + point < T
    sl = slice(t, t + point + 1)
    z = np.load('%s/%s.npz' % (CONV, scene))
    g = dict(frames=np.asarray(z['frames'])[sl].copy(), position=np.asarray(z['position'])[sl].copy(),
             quaternion=np.asarray(z['quaternion'])[sl].copy(), valid=np.asarray(z['valid'])[sl].astype(bool).copy(),
             object_ids=np.asarray(z['object_ids']).copy(), w2c=np.asarray(z['w2c']).copy())
    del z
    zz = dict(object_ids=g['object_ids'])
    g['role'] = H.roles(meta, zz)
    g['size_m'] = np.array([o['size_m'] for o in meta['objects']], float)
    g['types'] = [o['type'] for o in meta['objects']]
    g['n_gaussians'] = [o['n_gaussians'] for o in meta['objects']]
    g['t_turn_index'] = t
    g['t_return_frame'] = int(meta['frames'][T])
    g['frames_left'] = int(T - (t + point))           # annotated frames from the look end to t_return
    g['times_s'] = (g['frames'] - g['frames'][0]) / FPS
    g['t_return_s'] = (g['t_return_frame'] - g['frames'][0]) / FPS
    g['scene'] = scene
    g['point'] = point
    pts, own, why = shapes(meta, scene)               # first-frame Gaussians (frame index 0 = t_turn on cubes), relative to c0
    ids_meta = [int(o['id']) for o in meta['objects']]
    g['shape_points'], g['shape_owner'], g['shapes_note'] = pts, own, why
    g['shape_remapped'] = ids_meta != sorted(ids_meta)
    return g


PROCESSED = B + '/data/gs_physics/processed_data'


def shapes(meta, scene):
    """P3 (decision.md C65c ruling 3 (a)): the port's OWN shape loader; harness.shapes is no longer called, so the result does not
    depend on whether the shared harness has the T8 column fix. Rule: soft-id column c belongs to the object with id c + 1 (the
    converter's rule: gauss_obj = argmax + 1 = id), applied ONCE here. Every step repeats the accepted port 2 loader (harness.py
    before T8 + the port's remap) operation by operation, so the arrays are byte-equal to the accepted ones (shown in
    cube/port2/p3/): the label is the argmax of the camera-mean soft ids; columns >= the number of objects are dropped first (the old
    harness's filter); the points go through (X - c0[c]) + c0[c] before - c0[owner] (the accepted float arithmetic)."""
    gdir = os.path.join(PROCESSED, scene, 'gs', str(meta['frames'][0]))
    if not os.path.isdir(gdir):
        return np.zeros((0, 3)), np.zeros(0, int), 'missing %s' % gdir
    X = np.load(os.path.join(gdir, 'params_coarse.npz'))['means3D'][0].astype(np.float64)
    S = np.load(os.path.join(gdir, 'gs_soft_ids_coarse.npz'), allow_pickle=True)['gaussian_ids_to_object_ids']
    lab = S.mean(1).argmax(1)
    ids_meta = [int(o['id']) for o in meta['objects']]
    c0 = np.array([o['centroid_first_frame_m'] for o in meta['objects']], float)
    pre = lab < len(c0)
    col = np.asarray(lab[pre], int)
    Xabs = (X[pre] - c0[col]) + c0[col]
    own = np.array([ids_meta.index(int(l) + 1) if int(l) + 1 in ids_meta else -1 for l in col], int)
    keep = own >= 0
    return Xabs[keep] - c0[own[keep]], own[keep], None


def mover_after_look(scene, point):
    """mover positions (world) and frame numbers from the look end to t_return. PRIOR FIT ONLY (other folds)."""
    assert scene in set(L.dev_list()), scene
    tt = L.kept()[scene]
    t = int(tt['t_turn_index'])
    meta = json.load(open('%s/%s.json' % (CONV, scene)))
    z = np.load('%s/%s.npz' % (CONV, scene))
    role = H.roles(meta, dict(object_ids=z['object_ids']))
    m = int(np.where(role == 1)[0][0])
    sl = slice(t + point, len(meta['frames']))
    P = np.asarray(z['position'])[sl, m].copy(); V = np.asarray(z['valid'])[sl, m].astype(bool).copy()
    Pl = np.asarray(z['position'])[t:t + point + 1, m].copy(); Vl = np.asarray(z['valid'])[t:t + point + 1, m].astype(bool).copy()
    fr = np.asarray(z['frames'])[sl].copy()
    w2c = np.asarray(z['w2c']).copy()
    del z
    return dict(P=P, V=V, frames=fr, look_P=Pl, look_V=Vl, w2c=w2c)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp%d' % os.getpid()
    json.dump(obj, open(tmp, 'w'), indent=1, default=float)
    os.replace(tmp, path)
