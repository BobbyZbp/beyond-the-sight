"""CUBE-PHYS: the bowling physics filter (A0FIX settings) on cube_stacks DEV, boxes from size_m. Task card cards/C_physics_cubes.md,
design oov2/methods/cube_physics.md (fixed before any cube outcome). Fork: imports forecaster / filter / backend unchanged.
CPU only, one thread per process. Never reads TEST-CUBE (asserted through cube_rows.dev_and_folds / items).

    python cube_physics.py run   --points 8[,2] [--procs 8] [--N 1000] [--quick]   forecasts -> cube/phys_rows[_quick]/p<k>/
    python cube_physics.py check --points 8 [--quick]                             build check only (look-start poses, mover at rest)
    python cube_physics.py score --points 0,8[,2]                                 -> cube/pins_phys_p<k>.json, tables/cube_physics.csv
--quick: 3 DEV recordings (the first 3 usable in split order), N 20, output under phys_rows_quick (no scores printed).
"""
import argparse
import json
import os
import sys
import time
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np  # noqa: E402

BDIR = '/pscratch/sd/b/bobby/rfr_b'
OO = BDIR + '/oov2'
CU = OO + '/cube'
sys.path.insert(0, BDIR + '/deps/code/rfr-v2-stage0')
sys.path.insert(0, OO + '/code')
sys.path.insert(0, BDIR + '/deps/code/released-from-rest/results/setup/gs_physics')
from v3 import harness as H  # noqa: E402
import cube_rows as CR  # noqa: E402
import forecaster as FC  # noqa: E402
import backend as BK  # noqa: E402
import filter as FM  # noqa: E402
import pybullet as pb  # noqa: E402
from scenes import _R_to_quat, _frame_from_z, _quat_to_R  # noqa: E402

# A0FIX settings, unchanged (t1_units.py VARIANTS 'A0FIX' + prepare args)
FPS = 30.0
SIGMA = H.numbers()['noise_floor_train']['sigma_per_coordinate_m']     # 0.000851 m
SIGMA_MOVER = 0.00694
SCALE_S = 4.0
ROLLING_MAX = 0.002
SEED = 0
BK.PRIOR['rolling'] = (0.0, ROLLING_MAX)
BK.PIN_PROPS_ON_CAPSULE = True; BK.PIN_COM = 0.0568; BK.PIN_INERTIA = 'profile'    # --fixed-pins (capsules only; no box effect)
UPRIGHT_DEG = 20.0
LAYER_M = 0.02
PEN_M = 0.002
SHRINK, SHRINK_FLOOR = 0.98, 0.70
MOVER_MASS = 1000.0
CUBE_MAX_M = 0.12


def item_name(scene, point):
    return scene.replace('/', '__') + '__L%d' % (1 + point)


# --------------------------------------------------------------------------------------------- seen look -> g
def seen_of(scene, point):
    meta, z = H.load(scene)
    tt = {r['scene']: r for r in json.load(open(CU + '/tturn_dev.json'))['rows']}[scene]
    t = int(tt['t_turn_index']); T = len(meta['frames']) - 1
    assert t + point < T
    sl = slice(t, t + point + 1)
    frames = np.asarray(meta['frames'])[sl]
    role = H.roles(meta, z)
    shp, owner, why = H.shapes(meta, scene)
    L, K = len(frames), len(role)
    sig = np.full((L, K), SIGMA)
    sig[:, role == 1] = SIGMA_MOVER
    return dict(frames=frames, position=z['position'][sl], quaternion=z['quaternion'][sl], valid=z['valid'][sl].astype(bool),
                object_ids=z['object_ids'], role=role, size_m=np.array([o['size_m'] for o in meta['objects']], float),
                w2c=z['w2c'], shape_points=shp, shape_owner=owner, shapes_note=why,
                times_s=(frames - frames[0]) / FPS, t_return_s=(int(meta['frames'][T]) - frames[0]) / FPS,
                t_return_frame=int(meta['frames'][T]), scene=scene)


# --------------------------------------------------------------------------------------------- scene from the look (boxes)
def _box_support(axes, size, d):
    """half extent of a box (columns = axes, full sizes) along unit direction d"""
    return 0.5 * float(np.sum(np.abs(axes.T @ d) * np.asarray(size)))


def _pen(bodies_w, pairs_only=None):
    """max penetration (m, positive) per pair of boxes in world coordinates; returns {(i, j): depth}"""
    cid = pb.connect(pb.DIRECT)
    out = {}
    try:
        uid = {}
        for j, b in bodies_w.items():
            col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[v / 2 for v in b['size']], physicsClientId=cid)
            uid[j] = pb.createMultiBody(0, col, -1, b['centre'].tolist(), _R_to_quat(b['axes']), physicsClientId=cid)
        keys = sorted(uid)
        for a_ in range(len(keys)):
            for b_ in range(a_ + 1, len(keys)):
                i, j = keys[a_], keys[b_]
                if pairs_only is not None and not pairs_only(i, j):
                    continue
                cps = pb.getClosestPoints(uid[i], uid[j], 0.0, physicsClientId=cid)
                if cps:
                    d = -min(cp[8] for cp in cps)
                    if d > 0:
                        out[(i, j)] = d
    finally:
        pb.disconnect(cid)
    return out


def cube_from_seen(g):
    frames = np.asarray(g['frames'])
    P, Q, V = np.asarray(g['position'], float), np.asarray(g['quaternion'], float), np.asarray(g['valid'], bool)
    role = np.asarray(g['role']); ids = np.asarray(g['object_ids']); K = len(ids)
    pts_rel, owner = np.asarray(g['shape_points'], float), np.asarray(g['shape_owner'])
    notes = []
    first = [int(np.argmax(V[:, k])) if V[:, k].any() else None for k in range(K)]
    pts = {}
    for k in range(K):
        if first[k] is None:
            continue
        pts[k] = pts_rel[owner == k] @ _quat_to_R(Q[first[k], k]).T + P[first[k], k]
    movers = [k for k in range(K) if role[k] == 1 and first[k] is not None]
    cubes = [k for k in range(K) if role[k] in (0, 1, 2) and first[k] is not None]   # role 0 ('other'): static boxes built by the same rule
    if len(movers) != 1:
        return None, 'needs one mover with a pose, has %d' % len(movers)
    m = movers[0]
    vm = [i for i in range(len(frames)) if V[i, m]]
    if len(vm) < 2:
        return None, 'mover has %d valid look frame(s); the velocity needs 2' % len(vm)
    # up (design v2): unit normal of the least-squares plane through the camera centres, oriented towards the cameras
    cams = np.array([np.linalg.inv(w)[:3, 3] for w in np.asarray(g['w2c'], float)])
    cc = cams.mean(0); up = np.linalg.svd(cams - cc)[2][-1]
    objc = np.nanmean([P[first[k], k] for k in cubes if role[k] in (1, 2)], 0)
    up *= np.sign((cc - objc) @ up)
    xhint = P[vm[1], m] - P[vm[0], m]
    R = _frame_from_z(up, xhint)
    boxes = {}
    for k in cubes:                       # every cube box upright; heading = minimum-area rectangle of the points on the table plane
        size_sorted = sorted(g['size_m'][k], reverse=True)
        X = pts[k]
        if len(X) >= 10:                  # dense core (bowling's mover inlier rule): within 2 x the median distance of the median
            dd = np.linalg.norm(X - np.median(X, 0), axis=1)
            Xi = X[dd <= 2 * np.median(dd)]
            X = Xi if len(Xi) >= 10 else X
            md = X.mean(0)
            Y = (X - md) @ R[:, :2]
            try:
                from scipy.spatial import ConvexHull
                hv = Y[ConvexHull(Y).vertices]
            except Exception:
                hv = Y
            best = None
            for i in range(len(hv)):
                e = hv[(i + 1) % len(hv)] - hv[i]
                if np.linalg.norm(e) < 1e-9:
                    continue
                th = np.arctan2(e[1], e[0]); c_, s_ = np.cos(th), np.sin(th)
                Z = hv @ np.array([[c_, -s_], [s_, c_]])
                ar = np.ptp(Z[:, 0]) * np.ptp(Z[:, 1])
                if best is None or ar < best[0]:
                    best = (ar, th)
            th = best[1] if best else 0.0
            xb = np.cos(th) * R[:, 0] + np.sin(th) * R[:, 1]
            axes = _frame_from_z(up, xb)
            pr = (X - md) @ axes; lo, hi = np.percentile(pr, 2, axis=0), np.percentile(pr, 98, axis=0)
            centre = md + axes @ ((lo + hi) / 2)
            order = np.argsort(-(hi - lo))
            size = np.zeros(3); size[order] = size_sorted
        else:
            axes = R.copy(); centre = P[first[k], k].copy(); size = np.array(size_sorted)
            notes.append('object %d: < 10 points, axes = scene frame' % ids[k])
        boxes[k] = dict(axes=axes, centre=centre, size=size, size0=size.copy())
    bottom = {k: float(b['centre'] @ up) - _box_support(b['axes'], b['size'], up) for k, b in boxes.items()}
    small = [k for k in boxes if role[k] in (1, 2) and max(g['size_m'][k]) <= CUBE_MAX_M] or [k for k in boxes if role[k] in (1, 2)]
    bmin = min(bottom[k] for k in small)
    layer = [k for k in small if bottom[k] <= bmin + LAYER_M]
    h0 = float(np.median([bottom[k] for k in layer]))
    low = [k for k in boxes if k not in layer and bottom[k] < h0]
    for k in layer + low:
        boxes[k]['centre'] = boxes[k]['centre'] + (h0 - bottom[k]) * up
    layer = layer + low
    notes.append('table: from %d cube boxes (size_m <= %.2f m); %d bottom-layer boxes set on it, %d lifted out of it' % (len(small), CUBE_MAX_M, len(layer) - len(low), len(low)))
    # start overlap rule (design v4): an interpenetrating pair (> 2 mm) is shrunk in 2 % steps (floor 70 % of size_m) along the
    # direction that separates it: heights if the pair is stacked (centre offset along up > offset across), else the two
    # horizontal extents; a bottom-layer box keeps its bottom on the table
    for _ in range(60):
        pen = {q: d for q, d in _pen(boxes).items() if d > PEN_M}
        if not pen:
            break
        moved_any = False
        todo = {}
        for (i, j) in pen:
            dc = boxes[i]['centre'] - boxes[j]['centre']
            dz = abs(dc @ up); dxy = np.linalg.norm(dc - (dc @ up) * up)
            dims = [2] if dz > dxy else [0, 1]
            for q in (i, j):
                todo.setdefault(q, set()).update(dims)
        for q, dims in todo.items():
            bq = boxes[q]
            for dmn in dims:
                new = max(bq['size'][dmn] * SHRINK, bq['size0'][dmn] * SHRINK_FLOOR)
                if new < bq['size'][dmn] - 1e-9:
                    if dmn == 2 and q in layer:
                        bq['centre'] = bq['centre'] - 0.5 * (bq['size'][2] - new) * up
                    bq['size'][dmn] = new; moved_any = True
        if not moved_any:
            break
    pen_left = {q: d for q, d in _pen(boxes).items() if d > PEN_M}
    shrunk = {int(ids[k]): np.round(boxes[k]['size'] / boxes[k]['size0'], 2).tolist() for k in boxes if np.any(boxes[k]['size'] < boxes[k]['size0'] - 1e-9)}
    if shrunk:
        notes.append('shrunk (factor): %s; pairs still > 2 mm: %d (max %.1f mm)' % (shrunk, len(pen_left), 1000 * max(pen_left.values()) if pen_left else 0.0))
    if pen_left:
        notes.append('residual pairs (object ids, mm): %s' % [(int(ids[i]), int(ids[j]), round(1000 * d, 1)) for (i, j), d in pen_left.items()])
    pin_c = np.mean([boxes[k]['centre'] for k in cubes], 0)
    o = pin_c - ((pin_c @ up) - h0) * up
    to_s = lambda p: (p - o) @ R
    bodies = []
    for k in range(K):
        if first[k] is None or role[k] == -1:
            continue
        if k in boxes:
            b = {'name': ('mover%d' if k == m else 'cube%d' if role[k] == 2 else 'other%d') % ids[k], 'shape': 'box', 'size': [float(v) for v in boxes[k]['size']],
                 'role': 'mover' if k == m else 'object' if role[k] == 2 else 'static', 'Rw': boxes[k]['axes']}
            centre = boxes[k]['centre']
        else:                                                     # environment: bowling's rule unchanged
            X = pts[k]
            if len(X) < 4:
                continue
            c0 = X.mean(0); w_, v = np.linalg.eigh(np.cov((X - c0).T))
            pr = (X - c0) @ v; lo, hi = np.percentile(pr, 2, axis=0), np.percentile(pr, 98, axis=0)
            centre = c0 + v @ ((lo + hi) / 2)
            if np.linalg.det(v) < 0:
                v[:, 0] *= -1
            b = {'name': 'env%d' % ids[k], 'shape': 'box', 'size': list(np.maximum(hi - lo, 0.005)), 'role': 'static', 'Rw': v}
        f = first[k]
        b.update({'column': k, 'object_id': int(ids[k]), 'f_ref': f, 'p_ref': P[f, k].copy(), 'Rrel_ref': _quat_to_R(Q[f, k]),
                  'c_ref_w': centre.copy(), 'Rb_ref_s': R.T @ b.pop('Rw')})
        b['position'] = to_s(centre).tolist()
        b['quaternion'] = _R_to_quat(b['Rb_ref_s']).tolist()
        bodies.append(b)
    # bowling's safeguard: an environment box intersecting a cube / the mover by > 2 mm at the start is left out
    envj = []                             # design v5: environment boxes take part in the overlap rule and are never left out
    if envj:
        bw = {}
        for j, b in enumerate(bodies):
            Rw = R @ b['Rb_ref_s']
            bw[j] = dict(axes=Rw, centre=b['c_ref_w'], size=b['size'])
        pen = _pen(bw, pairs_only=lambda i, j: (bodies[i]['role'] == 'static') != (bodies[j]['role'] == 'static'))
        drop = {i if bodies[i]['role'] == 'static' else j for (i, j), d in pen.items() if d > PEN_M}
        for j in sorted(drop):
            notes.append('%s (environment box) intersects a cube at the start: left out' % bodies[j]['name'])
        bodies = [b for j, b in enumerate(bodies) if j not in drop]
    L = len(frames); Kb = len(bodies)
    pos = np.full((L, Kb, 3), np.nan); quat = np.full((L, Kb, 4), np.nan)
    for j, b in enumerate(bodies):
        k = b['column']
        for i in range(L):
            if not V[i, k]:
                continue
            dR = _quat_to_R(Q[i, k]) @ b['Rrel_ref'].T
            cw = P[i, k] + dR @ (b['c_ref_w'] - b['p_ref'])
            pos[i, j] = to_s(cw)
            quat[i, j] = _R_to_quat((R.T @ dR @ R) @ b['Rb_ref_s'])
    scene = {'bodies': bodies, 'table': {'z': 0.0}, 'R_scene_to_world': R.tolist(), 'origin_world': o.tolist(),
             'up_world': up.tolist(), 'notes': notes, 'scene_id': str(g.get('scene', ''))}
    obs = {'positions': pos, 'quaternions': quat, 'valid': np.isfinite(pos).all(-1), 'frames': frames}
    return (scene, obs), 'ok'


# --------------------------------------------------------------------------------------------- the driven mover
class CubeFilter(FC.TimedFilter):
    """TimedFilter whose mover is carried by the hand: at every engine step its pose is set on the line p0 + v0 t
    (look-start orientation, no vertical motion) with velocity v0; the model-error jitter at t_turn shifts the line."""

    def _run(self, scene0, c, times, switch=None):
        ids = self.w.build(scene0, c)
        mv = [j for j, b in enumerate(scene0['bodies']) if b['role'] == 'mover'][0]
        v0 = np.asarray(c['v0'], float); cid = self.w.cid

        pb.changeDynamics(ids[mv], -1, mass=MOVER_MASS, physicsClientId=cid)      # the hand: far heavier than any cube
        p0, q0 = pb.getBasePositionAndOrientation(ids[mv], physicsClientId=cid)
        p0 = np.array(p0); vv = [float(v0[0]), float(v0[1]), 0.0]
        nstep = [0]

        def switched():                   # the model-error jitter at t_turn moves the mover's line by its jitter
            pp, _ = pb.getBasePositionAndOrientation(ids[mv], physicsClientId=cid)
            p0[:] = np.array(pp) - np.array(vv) * (nstep[0] / BK.SIM_HZ)

        def hold():                       # carried by the hand: pose on the line p0 + v0 t (look start pose), velocity v0, no spin
            pp = p0 + np.array(vv) * (nstep[0] / BK.SIM_HZ)
            pb.resetBasePositionAndOrientation(ids[mv], pp.tolist(), q0, physicsClientId=cid)
            pb.resetBaseVelocity(ids[mv], vv, [0.0, 0.0, 0.0], physicsClientId=cid)
            pb.applyExternalForce(ids[mv], -1, [0.0, 0.0, 9.81 * MOVER_MASS], pp.tolist(), pb.WORLD_FRAME, physicsClientId=cid)
            nstep[0] += 1
        out_p = np.zeros((len(times), len(ids), 3)); out_q = np.zeros((len(times), len(ids), 4))
        step, done = 0, switch is None
        for k, t in enumerate(times):
            target = int(round(t * BK.SIM_HZ))
            while step < target:
                if not done and step >= int(round(switch[0] * BK.SIM_HZ)):
                    switch[1](ids); done = True; switched()
                hold()
                pb.stepSimulation(physicsClientId=cid); step += 1
            if not done and step >= int(round(switch[0] * BK.SIM_HZ)):
                switch[1](ids); done = True
            for j, uid in enumerate(ids):
                pp, qq = pb.getBasePositionAndOrientation(uid, physicsClientId=cid)
                out_p[k, j], out_q[k, j] = BK.frame_point(scene0['bodies'][j], pp, qq), qq
        return out_p, out_q


# --------------------------------------------------------------------------------------------- one item
def write_npz(path, **kw):
    tmp = path[:-4] + '.part%d.npz' % os.getpid()
    np.savez_compressed(tmp, **kw); os.replace(tmp, path)


def run_item(args):
    scene, point, N, outdir = args
    name = item_name(scene, point)
    out = os.path.join(outdir, name + '.npz')
    if os.path.exists(out):
        return dict(item=name, scene=scene, status='exists')
    t0 = time.time()
    try:
        g = seen_of(scene, point)
        res, why = cube_from_seen(g)
        if res is None:
            return dict(item=name, scene=scene, status='not run: ' + why, seconds=round(time.time() - t0, 1))
        scene_, obs = res
        cols = [b['column'] for b in scene_['bodies']]
        times, t_ret = FC._times(g, None)
        sig = np.full((len(times), len(cols)), SIGMA)
        for j, b in enumerate(scene_['bodies']):
            if b['role'] == 'mover':
                sig[:, j] = SIGMA_MOVER
        F = CubeFilter()
        ens = F.assimilate_t(scene_, obs, times, sig, N=N, seed=SEED, proposal=None, vhat='two')
        Ps, Qs, _ = F.forecast_t(ens, times, t_ret, sig, SCALE_S, SEED, frame_times=np.array([t_ret]))
        pw, qw = FC.to_contract(scene_, Ps, Qs)
        Ko = len(g['object_ids']); w = ens['w']
        posK = np.full((len(w), Ko, 3), np.nan); quatK = np.full((len(w), Ko, 4), np.nan)
        P_in, Q_in, V_in = g['position'], g['quaternion'], g['valid']
        for c in range(Ko):
            if c not in cols and V_in[:, c].any():
                i = int(np.nonzero(V_in[:, c])[0][-1]); posK[:, c] = P_in[i, c]; quatK[:, c] = Q_in[i, c]
        for j, c in enumerate(cols):
            posK[:, c] = pw[:, -1, j]; quatK[:, c] = qw[:, -1, j]
        rep = ens['report']
        write_npz(out, position=posK, quaternion=quatK, weight=w, notes=np.array(scene_['notes']))
        return dict(item=name, scene=scene, status='ok', seconds=round(time.time() - t0, 1), N=N, notes=scene_['notes'],
                    assim={k: rep[k] for k in ('ess_initial', 'n_stages', 'unique_final', 'rollouts')},
                    ess_final=float(1.0 / np.sum((w / w.sum()) ** 2)))
    except Exception as e:
        return dict(item=name, scene=scene, status='error: %r' % e, tb=traceback.format_exc()[-800:], seconds=round(time.time() - t0, 1))


def build_check(args):
    """look-start poses only: mover held at rest, causes at the prior centre, rolled to t_return; boxes drifting > 2 cm"""
    scene, point = args
    try:
        g = seen_of(scene, point)
        res, why = cube_from_seen(g)
        if res is None:
            return dict(scene=scene, status=why)
        scene_, obs = res
        sc0 = FM._scene_at(scene_, obs, 0)
        K = len(sc0['bodies'])
        c = FM.u_to_causes(np.full(7 + K, 0.5), K, np.zeros(2)); c['dx'] = c['dy'] = 0.0; c['v0'] = np.zeros(2)
        times, t_ret = FC._times(g, None)
        Pr, _ = CubeFilter()._run(sc0, c, np.array([0.0, min(0.1, t_ret), t_ret]))
        d = np.linalg.norm(Pr[-1] - Pr[0], axis=1)
        bod = sc0['bodies']; mv = [j for j, b in enumerate(bod) if b['role'] == 'mover'][0]
        resid = set()
        for n in scene_['notes']:
            if n.startswith('residual pairs'):
                import ast
                for i_, j_, _ in ast.literal_eval(n.split(': ', 1)[1]):
                    resid.update((i_, j_))
        cat = {'residual_pair': 0, 'above_mover': 0, 'free_fall': 0, 'other': 0}
        obj = [j for j, b in enumerate(bod) if b['name'].startswith('cube')]
        for j in obj:
            if d[j] <= 0.02:
                continue
            dp = np.asarray(bod[j]['position']) - np.asarray(bod[mv]['position'])
            if bod[j]['object_id'] in resid:
                cat['residual_pair'] += 1
            elif dp[2] > 0.02 and np.linalg.norm(dp[:2]) < 0.05:
                cat['above_mover'] += 1
            elif Pr[0, j, 2] - Pr[1, j, 2] > 0.03:
                cat['free_fall'] += 1
            else:
                cat['other'] += 1
        return dict(scene=scene, status='ok', n_obj=len(obj), n_drift2cm=int((d[obj] > 0.02).sum()), max_drift_mm=round(1000 * float(d[obj].max()), 1),
                    cause=cat, notes=scene_['notes'])
    except Exception as e:
        return dict(scene=scene, status='error: %r' % e)


def usable(point, quick):
    dev, fold, test = CR.dev_and_folds()
    tt = {r['scene']: r for r in json.load(open(CU + '/tturn_dev.json'))['rows']}
    out = []
    for s in dev:
        assert s not in test
        r = tt[s]
        if r['excluded'] is not None or r['t_turn_index'] is None:
            continue
        meta = json.load(open(os.path.join(H.ROOT, s + '.json')))
        if int(r['t_turn_index']) + point >= len(meta['frames']) - 1:
            continue
        out.append(s)
    return out[:3] if quick else out


def cmd_run(a):
    from multiprocessing import get_context
    for point in [int(x) for x in a.points.split(',')]:
        outdir = '%s/phys_rows%s/p%d' % (CU, '_quick' if a.quick else '', point)
        os.makedirs(outdir, exist_ok=True)
        scenes = usable(point, a.quick)
        N = 20 if a.quick else a.N
        print('point', point, 'items', len(scenes), 'N', N, time.strftime('%F %T'), flush=True)
        log = open(outdir + '/_log.jsonl', 'a')
        with get_context('fork').Pool(a.procs, maxtasksperchild=4) as pool:
            for r in pool.imap_unordered(run_item, [(s, point, N, outdir) for s in scenes], chunksize=1):
                r['point'] = point; r['time'] = time.strftime('%F %T')
                log.write(json.dumps(r, default=float) + '\n'); log.flush()
                print(r['item'], r['status'], r.get('seconds'), r.get('assim', ''), flush=True)
        log.close()


def cmd_check(a):
    from multiprocessing import get_context
    for point in [int(x) for x in a.points.split(',')]:
        scenes = usable(point, a.quick)
        with get_context('fork').Pool(a.procs) as pool:
            res = pool.map(build_check, [(s, point) for s in scenes], chunksize=1)
        f = '%s/phys_rows%s/buildcheck_p%d.json' % (CU, '_quick' if a.quick else '', point)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        json.dump(res, open(f, 'w'), indent=0, default=float)
        ok = [r for r in res if r['status'] == 'ok']
        print('point', point, 'scenes', len(res), 'built', len(ok), 'boxes', sum(r['n_obj'] for r in ok),
              'drifting > 2 cm at rest', sum(r['n_drift2cm'] for r in ok), 'in', sum(r['n_drift2cm'] > 0 for r in ok), 'scenes',
              {k: sum(r['cause'][k] for r in ok) for k in ok[0]['cause']} if ok else '')
        for r in res:
            if r['status'] != 'ok':
                print('  not built', r['scene'], r['status'])


# --------------------------------------------------------------------------------------------- scoring
NB = 10000


def stats(recs, per):
    """as oov2/code/g1_resolution.stats: per rec (hits, n_moved, fa, n_stayed); pooled ratios per resample"""
    from scipy.stats import norm
    X = np.array([per[s] for s in recs], float)
    h, nm, fa, ns = X.sum(0)
    dp = lambda h, nm, fa, ns: norm.ppf((h + .5) / (nm + 1)) - norm.ppf((fa + .5) / (ns + 1))
    idx = np.random.default_rng(0).integers(0, len(X), size=(NB, len(X)))
    S = X[idx].sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        Hb = np.where(S[:, 1] > 0, S[:, 0] / S[:, 1], np.nan)
        Fb = np.where(S[:, 3] > 0, S[:, 2] / S[:, 3], np.nan)
    Db = dp(S[:, 0], S[:, 1], S[:, 2], S[:, 3])
    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if np.isfinite(v).any() else (np.nan, np.nan)
    return dict(n_moved=int(nm), n_stayed=int(ns), H=h / nm if nm else np.nan, F=fa / ns if ns else np.nan,
                dprime=float(dp(h, nm, fa, ns)), Hci=ci(Hb), Fci=ci(Fb), dci=ci(Db))


def brier_ci(recs, sq):
    """pooled moved Brier over objects; CI by the same bootstrap over recordings (pooled sums per resample)"""
    X = np.array([[np.sum(sq[s]), len(sq[s])] for s in recs], float)
    idx = np.random.default_rng(0).integers(0, len(X), size=(NB, len(X)))
    S = X[idx].sum(1)
    b = S[:, 0] / S[:, 1]
    return float(X[:, 0].sum() / X[:, 1].sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def cmd_score(a):
    floor = H.d_floor()
    dev, fold, test = CR.dev_and_folds()
    lines = ['point,subset,method,n_items,n_run,n_rec,n_objects,n_moved,n_stayed,H,H_lo,H_hi,F,F_lo,F_hi,dprime,d_lo,d_hi,brier_moved,brier_lo,brier_hi']
    summary = []
    for point in [int(x) for x in a.points.split(',')]:
        outdir = '%s/phys_rows/p%d' % (CU, point)
        its = CR.items(point, dev, test)
        pins = {(r['scene'], int(r['object'])): r for r in json.load(open(CU + '/pins_p%d.json' % point))}
        logs = {}
        if os.path.exists(outdir + '/_log.jsonl'):
            for l in open(outdir + '/_log.jsonl'):
                r = json.loads(l); logs[r['scene']] = r
        rows, n_run = [], 0
        for it in its:
            s = it['scene']; f = os.path.join(outdir, item_name(s, point) + '.npz')
            st = logs.get(s, {}).get('status', 'not run: one-frame look' if point == 0 else 'missing')
            if not os.path.exists(f):
                for o, pr in pins.items():
                    if o[0] == s:
                        rows.append(dict(method='CUBE-PHYS', scene=s, object=o[1], split=pr['split'], outcome=pr['outcome'], fell=pr['fell'],
                                         p=None, p_fell=None, p_frozen=pr['p_frozen'], p_clim=pr['p_clim'], status=st))
                continue
            n_run += 1
            z = np.load(f)
            fc = dict(position=z['position'], quaternion=z['quaternion'], weight=z['weight'])
            for r in H.score_item(fc, it['truth'], floor):
                if r['role'] != 2:
                    continue
                pr = pins[(s, r['object'])]
                assert pr['outcome'] == r['outcome'] and pr['fell'] == r['fell']
                rows.append(dict(method='CUBE-PHYS', scene=s, object=r['object'], split=pr['split'], outcome=r['outcome'], fell=r['fell'],
                                 p=r['p'], p_fell=r['p_fell'], p_frozen=pr['p_frozen'], p_clim=pr['p_clim'], status='ok'))
        out = (a.dest or CU) + '/pins_phys_p%d.json' % point
        if os.path.exists(out) and not a.overwrite:
            raise SystemExit('%s exists (never overwrite results; --overwrite only for this script\'s own rerun)' % out)
        json.dump(dict(method='CUBE-PHYS', point=point, design='oov2/methods/cube_physics.md', n_items=len(its), n_run=n_run, rows=rows),
                  open(out, 'w'), indent=0)
        ok = [r for r in rows if r['p'] is not None]
        summary.append('+%d: %d / %d usable recordings run' % (point, n_run, len(its)))
        for sub in ('all', 'undecided'):
            sel = [r for r in ok if sub == 'all' or r['split'] == 'undecided']
            if not sel:
                lines.append('%d,%s,CUBE-PHYS,%d,%d,0,0,,,,,,,,,,,,,,' % (point, sub, len(its), n_run))
                continue
            for meth, key in (('CUBE-PHYS', 'p'), ('FROZEN', 'p_frozen'), ('CLIM', 'p_clim')):
                per, sq = {}, {}
                for r in sel:
                    c = r[key] >= 0.5; t = r['outcome'] == 1
                    x = per.setdefault(r['scene'], [0, 0, 0, 0])
                    x[0] += c and t; x[1] += t; x[2] += c and not t; x[3] += not t
                    sq.setdefault(r['scene'], []).append((r[key] - r['outcome']) ** 2)
                recs = sorted(per)
                st = stats(recs, per); br = brier_ci(recs, sq)
                lines.append('%d,%s,%s,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (
                    point, sub, meth, len(its), n_run, len(recs), len(sel), st['n_moved'], st['n_stayed'], st['H'], *st['Hci'],
                    st['F'], *st['Fci'], st['dprime'], *st['dci'], *br))
    open((a.dest or OO + '/tables') + '/cube_physics%s.csv' % a.suffix, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(summary)); print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'check', 'score'])
    ap.add_argument('--points', default='8'); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--N', type=int, default=1000); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--overwrite', action='store_true'); ap.add_argument('--suffix', default=''); ap.add_argument('--dest', default='')
    a = ap.parse_args()
    assert a.procs <= 8
    dict(run=cmd_run, check=cmd_check, score=cmd_score)[a.cmd](a)


if __name__ == '__main__':
    main()
