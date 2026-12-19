"""CUBE PORT 2 (cards/P2_cube_port2.md, decision.md C64): the box world and the particle filter for cube_stacks. New file; imports the
bowling physics (forecaster / filter / backend, read only) and changes none of it.

GEOMETRY (fixes of port 1's rest drift; every choice is stated in reports_w/P2_cube_port2.md):
  up      = unit normal of the plane through the 4 camera centres, oriented towards the cameras (port 1's rule).
  boxes   = one upright box per modelled object (cubes, the mover, objects of type "other"), from the object's dense-core first-frame
            Gaussians placed at its first valid look pose: heading = minimum-area rectangle of the core on the table plane;
            footprint = 2-98 % range of the core along the two horizontal box axes (NOT size_m: size_m is 4 standard deviations
            of the surface Gaussians, about 1.15 x the true extent for a uniform face, so neighbouring boxes overlapped);
            top = 98th percentile of the core along up (top faces are the best-seen faces).
  table   = median of the 2nd up-percentile of the lowest boxes (within 2 cm of the lowest).
  support = bottom-up in order of the top face: a box rests on the highest already placed box whose footprint covers >= 20 % of
            its own and whose top is >= 2 cm below its top, else on the table; bottom = that support's top (exact contact, no gap,
            no penetration); height = top - bottom (>= 1 cm).
  overlap = side-by-side pairs (vertical overlap > 2 mm) that interpenetrate > 1 mm: each box's near face retreats by half the
            depth + 0.5 mm (far face kept), extent floor 60 % of the start; past the floor the centres are moved apart.
  mass    = one density for every box (600 kg/m3, wood): the A0 per-body mass ratios are NOT used (cubes are one material; the
            mover is driven, so a ratio to it means nothing). Inertia = solid box.
DYNAMICS: PyBullet through backend.World (SIM_HZ 240, A0FIX settings: rolling resistance U[0, 0.002]); friction and restitution are
  the A0 causes (one value for all bodies and the table, U[0.1, 1] and U[0, 0.6]).
THE MOVER (role 1, the converter's first mover: a hand-carried box) is driven, not free: a heavy body (1000 kg, gravity
  compensated) re-posed every engine step on its path, look-start orientation, no vertical motion.
  look      : p0 + (dx, dy) + v0 t, v0 = v_hat (first two look frames) scaled U[0.7, 1.3] and turned U[-10, 10] deg (A0 causes).
  after look: p_end + a(t') e1 + b(t') e2, (a, b) = the post-look path of a DONOR recording of the OTHER folds (cube2_prior.py),
            e1 = direction of this particle's v0, e2 = up x e1. The donor is chosen by the particle coordinate u[7 + mover]
            (A0's mover mass-ratio coordinate, unused by A0: the look does not constrain it, so its posterior = the prior).
MODEL ERROR at the look end (A0, scale s = 4): friction / restitution offsets N(0, (0.1 s)^2) clipped to the prior; a pose jitter
  N(0, (s sigma)^2) in x, y drawn ONCE PER CLUSTER of touching boxes (gap < 3 mm at the look start) and applied to the whole
  cluster (per-box jitter would push touching boxes into each other); no jitter on the driven mover (its uncertainty after the
  look is the donor path).
"""
import os
import sys

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cube2_lib as C  # noqa: E402

sys.path.insert(0, C.B + '/deps/code/released-from-rest/results/setup/gs_physics')
import backend as BK  # noqa: E402
import filter as FM  # noqa: E402
import forecaster as FC  # noqa: E402
import pybullet as pb  # noqa: E402
from scenes import _R_to_quat, _frame_from_z, _quat_to_R  # noqa: E402

H = C.H
# A0FIX settings (t1_units.py VARIANTS 'A0FIX'), unchanged where they apply
SIGMA = H.numbers()['noise_floor_train']['sigma_per_coordinate_m']     # 0.000851 m (cubes: the pins' noise floor)
SIGMA_MOVER = 0.00694                                                    # the bowling mover's sigma (mover -> ball)
SCALE_S = 4.0
BK.PRIOR['rolling'] = (0.0, 0.002)
N_PART = 1000
SEED = 0
# geometry constants (fixed before any roll-out; not tuned on any outcome)
CORE_K = 2.0          # dense core: within 2 x the median distance to the median (bowling's mover inlier rule, port 1)
PCT = 2.0             # footprint / top percentiles
SUPPORT_FRAC = 0.20
H_MIN_STEP = 0.02
H_MIN = 0.01
SUPPORT_LEVEL = 0.01  # supports whose tops are within 1 cm of the highest one carry the box together (bridging)
COM_IN = 0.01         # the centre of mass is kept 1 cm inside the supports' footprints
AIR_M = 0.03         # a box with no support below whose lowest seen points are > 3 cm above the table is not put on the table
VERT_OVERLAP = 0.002
PEN_TOL = 0.001
MARGIN = 0.0005
FLOOR = 0.60
TOUCH = 0.003
DENSITY = 600.0
MOVER_MASS = 1000.0
SLEEP = False         # resting boxes asleep until touched (variant reported beside the bar; default off)


# --------------------------------------------------------------------------------------------- geometry
def _closest(boxes, pairs_only=None, dist=0.0):
    """{(i, j): (signed distance, normal on j -> i)} for boxes {key: dict(axes, centre, size)} closer than dist"""
    cid = pb.connect(pb.DIRECT)
    out = {}
    try:
        uid = {}
        for j, b in boxes.items():
            col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[max(v, 1e-4) / 2 for v in b['size']], physicsClientId=cid)
            uid[j] = pb.createMultiBody(0, col, -1, np.asarray(b['centre']).tolist(), _R_to_quat(b['axes']).tolist(), physicsClientId=cid)
        keys = sorted(uid)
        for a_ in range(len(keys)):
            for b_ in range(a_ + 1, len(keys)):
                i, j = keys[a_], keys[b_]
                if pairs_only is not None and not pairs_only(i, j):
                    continue
                cps = pb.getClosestPoints(uid[i], uid[j], dist, physicsClientId=cid)
                if cps:
                    c = min(cps, key=lambda x: x[8])
                    out[(i, j)] = (float(c[8]), np.array(c[7]))
    finally:
        pb.disconnect(cid)
    return out


def _inside_frac(bk, bj, E):
    """share of k's footprint (9 x 9 grid) inside j's footprint; E: 3 x 2 plane basis"""
    s = np.linspace(-0.5, 0.5, 9)
    gx, gy = np.meshgrid(s, s)
    loc = np.stack([gx.ravel() * bk['size'][0], gy.ravel() * bk['size'][1]], 1)
    pts = bk['centre'][None] + loc @ bk['axes'][:, :2].T
    rel = (pts - bj['centre'][None]) @ bj['axes'][:, :2]
    ok = (np.abs(rel[:, 0]) <= bj['size'][0] / 2) & (np.abs(rel[:, 1]) <= bj['size'][1] / 2)
    return float(ok.mean())


def _com_snap(bk, sups):
    """move bk['ctr2'] (horizontal) the least distance that puts it inside the convex hull of its supports' footprints, each
    shrunk by COM_IN; returns the shift (m)."""
    E = bk['axes'][:, :2]
    pts = []
    for b in sups:
        hx, hy = max(b['size'][0] / 2 - COM_IN, 1e-4), max(b['size'][1] / 2 - COM_IN, 1e-4)
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            pts.append((b['ctr2'] + b['axes'][:, 0] * sx * hx + b['axes'][:, 1] * sy * hy) @ E)
    pts = np.array(pts); c = bk['ctr2'] @ E
    try:
        from scipy.spatial import ConvexHull
        hull = pts[ConvexHull(pts).vertices]
    except Exception:
        hull = pts
    inside = True
    n = len(hull)
    area2 = sum(hull[i, 0] * hull[(i + 1) % n, 1] - hull[(i + 1) % n, 0] * hull[i, 1] for i in range(n))
    sgn = 1.0 if area2 >= 0 else -1.0
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        if sgn * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 0:
            inside = False
            break
    if inside:
        return 0.0
    best = None
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        ab = b - a
        t = float(np.clip((c - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
        q = a + t * ab
        if best is None or np.linalg.norm(q - c) < np.linalg.norm(best - c):
            best = q
    d2 = best - c
    bk['ctr2'] = bk['ctr2'] + E @ d2
    return float(np.linalg.norm(d2))


def build(g, one_frame_ok=False):
    """look -> (scene, obs, info). scene / obs in the format of forecaster.from_seen (bodies, R_scene_to_world, origin_world)."""
    frames = np.asarray(g['frames'])
    P, Q, V = np.asarray(g['position'], float), np.asarray(g['quaternion'], float), np.asarray(g['valid'], bool)
    role = np.asarray(g['role']); ids = np.asarray(g['object_ids']); K = len(ids)
    pts_rel, owner = np.asarray(g['shape_points'], float), np.asarray(g['shape_owner'])
    notes = []
    first = [int(np.argmax(V[:, k])) if V[:, k].any() else None for k in range(K)]
    movers = [k for k in range(K) if role[k] == 1 and first[k] is not None]
    if len(movers) != 1:
        return None, 'needs one mover with a pose, has %d' % len(movers)
    m = movers[0]
    vm = [i for i in range(len(frames)) if V[i, m]]
    if len(vm) < 2 and not (one_frame_ok and len(vm) == 1):
        return None, 'mover has %d valid look frame(s); the velocity needs 2' % len(vm)
    model = [k for k in range(K) if role[k] in (0, 1, 2) and first[k] is not None]
    cams = np.array([np.linalg.inv(w)[:3, 3] for w in np.asarray(g['w2c'], float)])
    cc = cams.mean(0); up = np.linalg.svd(cams - cc)[2][-1]
    objc = np.nanmean([P[first[k], k] for k in model], 0)
    up *= np.sign((cc - objc) @ up)
    if len(vm) >= 2:
        R = _frame_from_z(up, P[vm[1], m] - P[vm[0], m])
    else:                                            # +0 (one look frame): scene x axis = direction mover -> nearest cube
        cz = [k for k in range(K) if role[k] == 2 and V[0, k]]
        nk = min(cz, key=lambda k: np.linalg.norm(P[0, k] - P[0, m]))
        R = _frame_from_z(up, P[0, nk] - P[0, m])
    boxes, raw = {}, {}
    for k in model:
        X = pts_rel[owner == k] @ _quat_to_R(Q[first[k], k]).T + P[first[k], k] if (owner == k).any() else np.zeros((0, 3))
        if len(X) >= 10:
            dd = np.linalg.norm(X - np.median(X, 0), axis=1)
            Xi = X[dd <= CORE_K * np.median(dd)]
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
            axes = _frame_from_z(up, np.cos(th) * R[:, 0] + np.sin(th) * R[:, 1])
            pr = (X - md) @ axes
            lo, hi = np.percentile(pr, PCT, axis=0), np.percentile(pr, 100 - PCT, axis=0)
            ctr = md + axes[:, :2] @ ((lo[:2] + hi[:2]) / 2)
            ctr = ctr - (ctr @ up) * up
            fx, fy = hi[0] - lo[0], hi[1] - lo[1]
            top = float(md @ up + hi[2]); low = float(md @ up + lo[2])
            src = 'points'
        else:                                        # too few Gaussians: size_m (sorted, two largest = footprint) at the pose
            axes = R.copy(); s = sorted(g['size_m'][k], reverse=True)
            p0 = P[first[k], k]; ctr = p0 - (p0 @ up) * up; fx, fy = s[0], s[1]
            top = float(p0 @ up + s[2] / 2); low = float(p0 @ up - s[2] / 2); src = 'size_m'
            notes.append('object %d: < 10 Gaussians, footprint and height from size_m' % ids[k])
        raw[k] = dict(centre_obs=P[first[k], k].copy())
        boxes[k] = dict(axes=axes, ctr2=ctr, size=np.array([fx, fy, 0.0]), top=top, low=low, src=src)
    # table: lowest boxes
    lows = np.array([boxes[k]['low'] for k in model])
    h0 = float(np.median(lows[lows <= lows.min() + 0.02]))
    # seen moving in the look (cube PROTOCOL A1 / v3.curve.split: some valid look frame after t_turn is "moved" against the t_turn
    # pose by the harness rule; look poses only)
    seen = {}
    for k in model:
        seen[k] = bool(V[0, k] and any(V[i, k] and H.outcome(P[0, k], Q[0, k], P[i, k], Q[i, k])[0] for i in range(1, len(frames))))
    # support, bottom-up by top face
    order = sorted(model, key=lambda k: boxes[k]['top'])
    placed, support, hshift = [], {}, {}
    for k in order:
        bk = boxes[k]
        tmpk = dict(axes=bk['axes'], centre=bk['ctr2'], size=bk['size'])
        cand, part = [], []
        for j in placed:
            bj = boxes[j]
            if bj['top'] > bk['top'] - H_MIN_STEP:
                continue
            f = _inside_frac(tmpk, dict(axes=bj['axes'], centre=bj['ctr2'], size=bj['size']), None)
            if f >= SUPPORT_FRAC:
                cand.append(j)
            elif f > 0:
                part.append(j)
        hk = bk['top'] - bk['low']
        sup_boxes = []
        if cand:
            j = max(cand, key=lambda j: boxes[j]['top']); bottom = boxes[j]['top']; support[k] = int(ids[j])
            sup_boxes = [q for q in cand + part if boxes[q]['top'] >= bottom - SUPPORT_LEVEL]
        elif bk['low'] - h0 <= AIR_M:
            bottom = h0; support[k] = 'table'
        elif seen[k]:                                # in flight in the look (seen moving, nothing below): seen extent kept
            bottom = min(bk['low'], bk['top'] - H_MIN); support[k] = 'air'
        else:                                        # at rest in the look with no seen support: SNAPPED DOWN onto the highest
            if part:                                 # box below that it overlaps, else the table, keeping its seen height
                j = max(part, key=lambda j: boxes[j]['top']); bottom = boxes[j]['top']; support[k] = 'snapped onto %d' % ids[j]
                sup_boxes = [q for q in part if boxes[q]['top'] >= bottom - SUPPORT_LEVEL]
            else:
                bottom = h0; support[k] = 'snapped onto table'
            bk['top'] = bottom + float(np.clip(hk, H_MIN, 0.12))
        top = max(bk['top'], bottom + H_MIN)
        bk['bottom'], bk['top'] = bottom, top
        bk['size'][2] = top - bottom
        if sup_boxes:                                # HORIZONTAL SNAP: the centre of mass must lie over its supports (convex
            hshift[k] = _com_snap(bk, [boxes[q] for q in sup_boxes])   # hull of their footprints, 1 cm inside); minimal move
        placed.append(k)
    for k in model:
        b = boxes[k]
        b['centre'] = b['ctr2'] + (b['bottom'] + b['size'][2] / 2) * up
        b['size0'] = b['size'].copy()
    # side-by-side interpenetration
    side = lambda i, j: (min(boxes[i]['top'], boxes[j]['top']) - max(boxes[i]['bottom'], boxes[j]['bottom'])) > VERT_OVERLAP
    n_iter, shifted = 0, set()
    for n_iter in range(60):
        pen = {q: v for q, v in _closest(boxes, side).items() if v[0] < -PEN_TOL}
        if not pen:
            break
        for (i, j), (d, n) in pen.items():
            n = n - (n @ up) * up
            if np.linalg.norm(n) < 0.3:
                n = boxes[i]['centre'] - boxes[j]['centre']; n = n - (n @ up) * up
            n = n / max(np.linalg.norm(n), 1e-9)            # from j to i
            need = -d / 2 + MARGIN
            for q, sgn in ((i, 1.0), (j, -1.0)):
                b = boxes[q]
                ax = int(np.argmax(np.abs(b['axes'][:, :2].T @ n)))
                cos = abs(float(b['axes'][:, ax] @ n))
                cut = min(need / max(cos, 0.5), b['size'][ax] - FLOOR * b['size0'][ax])
                if cut > 0:
                    b['size'][ax] -= cut
                    b['centre'] = b['centre'] + sgn * n * cut / 2
                rest = need - cut * max(cos, 0.5)
                if rest > 1e-5:
                    b['centre'] = b['centre'] + sgn * n * rest; shifted.add(int(ids[q]))
    pen_left = {q: v for q, v in _closest(boxes).items() if v[0] < -PEN_TOL}
    # clusters of touching boxes (jitter unit)
    near = _closest({k: boxes[k] for k in model if k != m}, dist=TOUCH)
    parent = {k: k for k in model}

    def fnd(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for (i, j), (d, _) in near.items():
        if d < TOUCH:
            parent[fnd(i)] = fnd(j)
    cluster = {k: fnd(k) for k in model}
    shrink = {int(ids[k]): np.round(boxes[k]['size'][:2] / np.maximum(boxes[k]['size0'][:2], 1e-9), 2).tolist() for k in model
              if np.any(boxes[k]['size'][:2] < boxes[k]['size0'][:2] - 1e-6)}
    snap = {int(ids[k]): float(np.linalg.norm(boxes[k]['centre'] - raw[k]['centre_obs'])) for k in model}
    info = dict(table_h0=h0, support={int(ids[k]): support[k] for k in model}, shrunk=shrink, shifted=sorted(shifted),
                overlap_iters=n_iter, residual_pairs=[(int(ids[i]), int(ids[j]), round(-1000 * v[0], 1)) for (i, j), v in pen_left.items()],
                heights_mm={int(ids[k]): round(1000 * boxes[k]['size'][2], 1) for k in model},
                snap_mm={o: round(1000 * v, 1) for o, v in snap.items()},
                n_clusters=len(set(cluster[k] for k in model if k != m)), src={int(ids[k]): boxes[k]['src'] for k in model},
                hshift_mm={int(ids[k]): round(1000 * v, 1) for k, v in hshift.items()}, seen_moving={int(ids[k]): seen[k] for k in model})
    if pen_left:
        notes.append('residual pairs > 1 mm (object ids, mm): %s' % info['residual_pairs'])
    # scene frame: origin on the table under the mean box centre
    pin_c = np.mean([boxes[k]['centre'] for k in model], 0)
    o = pin_c - ((pin_c @ up) - h0) * up
    to_s = lambda p: (p - o) @ R
    bodies = []
    for k in model:
        bx = boxes[k]
        rl = 'mover' if k == m else 'object'
        nm = ('mover%d' if k == m else 'cube%d' if role[k] == 2 else 'other%d') % ids[k]
        b = {'name': nm, 'shape': 'box', 'size': [float(v) for v in bx['size']], 'role': rl, 'column': k, 'object_id': int(ids[k]),
             'kind': int(role[k]), 'cluster': int(cluster[k]), 'seen_moving': seen[k], 'f_ref': first[k], 'p_ref': P[first[k], k].copy(),
             'Rrel_ref': _quat_to_R(Q[first[k], k]), 'c_ref_w': bx['centre'].copy(), 'Rb_ref_s': R.T @ bx['axes']}
        b['position'] = to_s(bx['centre']).tolist()
        b['quaternion'] = _R_to_quat(b['Rb_ref_s']).tolist()
        bodies.append(b)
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
    scene = {'bodies': bodies, 'table': {'z': 0.0}, 'R_scene_to_world': R.tolist(), 'origin_world': o.tolist(), 'up_world': up.tolist(),
             'notes': notes, 'scene_id': str(g.get('scene', ''))}
    obs = {'positions': pos, 'quaternions': quat, 'valid': np.isfinite(pos).all(-1), 'frames': frames}
    return (scene, obs, info), 'ok'


# --------------------------------------------------------------------------------------------- the filter
def box_inertia(m, s):
    a, b, c = s
    return [m * (b * b + c * c) / 12, m * (a * a + c * c) / 12, m * (a * a + b * b) / 12]


class CubeFilter2(FC.TimedFilter):
    """A0's TimedFilter (assimilate_t unchanged) with the box world: masses by density, the driven mover (look: constant v0; after
    the look: the donor path chosen by u[7 + mover]), optional removal / holding of the mover (rest checks)."""

    def __init__(self, donors=None, t_look_end=0.0):
        super().__init__()
        self.donors = donors or []           # list of dict(t=(n,), a=(n,), b=(n,)) in seconds / metres
        self.t_look_end = float(t_look_end)
        self.mover_mode = 'driven'           # 'driven' | 'held' (at its look-start pose, v = 0) | 'removed'
        self.vhat_override = None            # +0: unit direction (scene frame) mover -> nearest cube; the path is the donor's

    def assimilate_t(self, scene, obs, times, sigma, N=1000, seed=0, proposal=None, moves=2, vhat='two'):
        """A0's assimilate_t; at +0 (one look frame, no velocity) v_hat = vhat_override and everything else is A0's code
        (copied from forecaster.TimedFilter.assimilate_t; with one frame the likelihood only sees the mover offset)."""
        if self.vhat_override is None:
            return super().assimilate_t(scene, obs, times, sigma, N=N, seed=seed, proposal=proposal, moves=moves, vhat=vhat)
        rng = np.random.default_rng(seed)
        scene0 = FM._scene_at(scene, obs, 0)
        K = len(scene0['bodies']); d = 7 + K
        v_hat = np.asarray(self.vhat_override, float)
        self._lf = lambda u: self.loglik_t(scene0, obs, u, times, sigma, v_hat)
        U = rng.uniform(size=(N, d)); ll = np.array([self._lf(u) for u in U]); lw = np.zeros(N)
        w = np.exp(ll - ll.max()); w /= w.sum()
        report = {'N': N, 'ess_initial': round(float(1 / (w ** 2).sum()), 1), 'stages': []}
        beta = 0.0
        while beta < 1.0:
            def ess_at(b_):
                x = lw + (b_ - beta) * ll; v = np.exp(x - x.max()); v /= v.sum(); return 1 / (v ** 2).sum()
            if ess_at(1.0) >= N / 2:
                nb = 1.0
            else:
                lo, hi = beta, 1.0
                for _ in range(40):
                    mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if ess_at(mid) >= N / 2 else (lo, mid)
                nb = max(lo, beta + 1e-6)
            lw = lw + (nb - beta) * ll; beta = nb
            w = np.exp(lw - lw.max()); w /= w.sum(); ess = float(1 / (w ** 2).sum())
            stage = {'beta': round(beta, 6), 'ess': round(ess, 1)}
            if ess < N / 2 or beta < 1.0:
                pos = (rng.uniform() + np.arange(N)) / N
                idx = np.minimum(np.searchsorted(np.cumsum(w), pos), N - 1)
                U, ll = U[idx].copy(), ll[idx].copy(); lw = np.zeros(N)
                sd = np.maximum(U.std(0) * 0.5, 1e-3); acc = 0
                for _ in range(moves):
                    prop = U + rng.normal(0, 1, size=U.shape) * sd
                    prop = np.abs(prop); prop = 1 - np.abs(1 - prop)
                    llp = np.array([self._lf(u) for u in prop])
                    ok = np.log(rng.uniform(size=N)) < beta * (llp - ll)
                    U[ok], ll[ok] = prop[ok], llp[ok]; acc += int(ok.sum())
                stage.update({'resampled': True, 'unique_after_resample': int(len(np.unique(idx))), 'acceptance': round(acc / (moves * N), 3)})
                w = np.full(N, 1.0 / N)
            report['stages'].append(stage)
            if len(report['stages']) > 200:
                report['stopped'] = 'more than 200 stages'; break
        report['n_stages'] = len(report['stages'])
        report['rollouts'] = N * (1 + moves * sum(1 for s_ in report['stages'] if s_.get('resampled')))
        report['unique_final'] = int(len(np.unique(U.round(9), axis=0)))
        return {'U': U, 'w': w, 'loglik': ll, 'v_hat': v_hat, 'scene0': scene0, 'report': report}

    def donor_index(self, c, mv):
        if not self.donors:
            return -1
        lo, hi = np.log(BK.PRIOR['mass_ratio'])
        u = (np.log(c['mass_ratio'][mv]) - lo) / (hi - lo)
        return min(int(np.clip(u, 0, 1 - 1e-12) * len(self.donors)), len(self.donors) - 1)

    def donor_of(self, c, mv):
        i = self.donor_index(c, mv)
        return self.donors[i] if i >= 0 else None

    def _build(self, scene0, c):
        sc = scene0
        if self.mover_mode == 'removed':
            sc = dict(scene0); sc['bodies'] = [b for b in scene0['bodies'] if b['role'] != 'mover']
        ids = self.w.build(sc, c)
        cid = self.w.cid
        for uid, b in zip(ids, sc['bodies']):
            if b['role'] == 'mover':
                pb.changeDynamics(uid, -1, mass=MOVER_MASS, localInertiaDiagonal=box_inertia(MOVER_MASS, b['size']), physicsClientId=cid)
            else:
                mm = DENSITY * float(np.prod(b['size']))
                pb.changeDynamics(uid, -1, mass=mm, localInertiaDiagonal=box_inertia(mm, b['size']), physicsClientId=cid)
                if SLEEP:
                    pb.changeDynamics(uid, -1, activationState=pb.ACTIVATION_STATE_ENABLE_SLEEPING, physicsClientId=cid)
                    pb.changeDynamics(uid, -1, activationState=pb.ACTIVATION_STATE_SLEEP, physicsClientId=cid)
        return ids, sc

    def _run(self, scene0, c, times, switch=None):
        ids, sc = self._build(scene0, c)
        cid = self.w.cid
        mvl = [j for j, b in enumerate(sc['bodies']) if b['role'] == 'mover']
        mv = mvl[0] if mvl else None
        mv0 = [j for j, b in enumerate(scene0['bodies']) if b['role'] == 'mover'][0]
        don = self.donor_of(c, mv0) if mv is not None and self.mover_mode == 'driven' else None
        if mv is not None:
            p0, q0 = pb.getBasePositionAndOrientation(ids[mv], physicsClientId=cid)
            p0 = np.array(p0)
            vv = np.array([float(c['v0'][0]), float(c['v0'][1]), 0.0]) if self.mover_mode == 'driven' else np.zeros(3)
            sp = np.linalg.norm(vv[:2])
            e1 = vv / sp if sp > 1e-9 else np.array([1.0, 0.0, 0.0])
            e2 = np.array([-e1[1], e1[0], 0.0])
        nstep = [0]

        def where(n):
            t = n / BK.SIM_HZ
            if t <= self.t_look_end or don is None:
                return p0 + vv * t, vv
            tp = t - self.t_look_end
            pe = p0 + vv * self.t_look_end
            a = np.interp(tp, don['t'], don['a']); b = np.interp(tp, don['t'], don['b'])
            a2 = np.interp(tp + 1.0 / BK.SIM_HZ, don['t'], don['a']); b2 = np.interp(tp + 1.0 / BK.SIM_HZ, don['t'], don['b'])
            return pe + a * e1 + b * e2, ((a2 - a) * e1 + (b2 - b) * e2) * BK.SIM_HZ

        def hold():
            if mv is None:
                nstep[0] += 1
                return
            pp, v_ = where(nstep[0])
            pb.resetBasePositionAndOrientation(ids[mv], pp.tolist(), q0, physicsClientId=cid)
            pb.resetBaseVelocity(ids[mv], v_.tolist(), [0.0, 0.0, 0.0], physicsClientId=cid)
            pb.applyExternalForce(ids[mv], -1, [0.0, 0.0, 9.81 * MOVER_MASS], pp.tolist(), pb.WORLD_FRAME, physicsClientId=cid)
            nstep[0] += 1
        out_p = np.full((len(times), len(scene0['bodies']), 3), np.nan); out_q = np.full((len(times), len(scene0['bodies']), 4), np.nan)
        cols = [j for j, b in enumerate(scene0['bodies']) if not (self.mover_mode == 'removed' and b['role'] == 'mover')]
        step, done = 0, switch is None
        for k, t in enumerate(times):
            target = int(round(t * BK.SIM_HZ))
            while step < target:
                if not done and step >= int(round(switch[0] * BK.SIM_HZ)):
                    switch[1](ids, sc); done = True
                hold()
                pb.stepSimulation(physicsClientId=cid); step += 1
            if not done and step >= int(round(switch[0] * BK.SIM_HZ)):
                switch[1](ids, sc); done = True
            for jj, uid in enumerate(ids):
                pp, qq = pb.getBasePositionAndOrientation(uid, physicsClientId=cid)
                out_p[k, cols[jj]], out_q[k, cols[jj]] = pp, qq
        return out_p, out_q

    def model_error(self, c, rng, sigma_jit, K, scene0):
        """A0's model-error draw (same stream order: dmu, de, then a K x 3 jitter), applied per cluster."""
        P_ = BK.PRIOR
        dmu, de = rng.normal(0, 0.1 * SCALE_S, 2)
        jit = rng.normal(0, 1, (K, 3)) * (SCALE_S * np.asarray(sigma_jit, float))[:, None]; jit[:, 2] = 0
        cl = [b.get('cluster', j) for j, b in enumerate(scene0['bodies'])]
        lead = {}
        for j, b in enumerate(scene0['bodies']):
            if b['role'] != 'mover':
                lead.setdefault(cl[j], j)
        jit_c = np.array([jit[lead[cl[j]]] if scene0['bodies'][j]['role'] != 'mover' else np.zeros(3) for j in range(K)])
        mu = float(np.clip(c['mu'] + dmu, *P_['mu'])); e = float(np.clip(c['e'] + de, *P_['e']))
        cid = self.w.cid
        col_of = {b['name']: j for j, b in enumerate(scene0['bodies'])}

        def apply(ids, sc):
            pb.changeDynamics(0, -1, lateralFriction=mu, restitution=e, physicsClientId=cid)
            for uid, b in zip(ids, sc['bodies']):
                pb.changeDynamics(uid, -1, lateralFriction=mu, restitution=e, physicsClientId=cid)
                if b['role'] == 'mover':
                    continue
                jj = col_of[b['name']]
                if not np.any(jit_c[jj]):
                    continue
                p_, q_ = pb.getBasePositionAndOrientation(uid, physicsClientId=cid)
                v_, w_ = pb.getBaseVelocity(uid, physicsClientId=cid)
                pb.resetBasePositionAndOrientation(uid, (np.array(p_) + jit_c[jj]).tolist(), q_, physicsClientId=cid)
                pb.resetBaseVelocity(uid, v_, w_, physicsClientId=cid)
        return apply

    def forecast_c(self, ens, times_seen, t_ret, sigma_jit, seed=0, frame_times=None):
        rng = np.random.default_rng(seed + 1)
        scene0 = ens['scene0']; K = len(scene0['bodies'])
        sj = np.broadcast_to(np.asarray(sigma_jit, float), (len(times_seen), K)).mean(0)
        ft = np.asarray(frame_times if frame_times is not None else list(times_seen) + [t_ret], float)
        Ps, Qs = [], []
        for u in ens['U']:
            c = FM.u_to_causes(u, K, ens['v_hat'])
            ap = self.model_error(c, rng, sj, K, scene0)
            P, Q = self._run(scene0, c, ft, switch=(float(times_seen[-1]), ap))
            Ps.append(P); Qs.append(Q)
        return np.array(Ps), np.array(Qs), ft


def sigma_of(scene, L):
    sig = np.full((L, len(scene['bodies'])), SIGMA)
    for j, b in enumerate(scene['bodies']):
        if b['role'] == 'mover':
            sig[:, j] = SIGMA_MOVER
    return sig


def to_K(g, scene, Ps, Qs):
    """scene-frame final poses (N, Kb) -> contract arrays (N, K) over the recording's object columns (A0's export rule:
    objects not modelled keep their last seen look pose)."""
    pw, qw = FC.to_contract(scene, Ps, Qs)
    cols = [b['column'] for b in scene['bodies']]
    Ko = len(g['object_ids']); N = Ps.shape[0]
    posK = np.full((N, Ko, 3), np.nan); quatK = np.full((N, Ko, 4), np.nan)
    for c in range(Ko):
        if c not in cols and g['valid'][:, c].any():
            i = int(np.nonzero(g['valid'][:, c])[0][-1]); posK[:, c] = g['position'][i, c]; quatK[:, c] = g['quaternion'][i, c]
    for j, c in enumerate(cols):
        posK[:, c] = pw[:, -1, j]; quatK[:, c] = qw[:, -1, j]
    return posK, quatK


def write_npz(path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '.part%d.npz' % os.getpid()
    np.savez_compressed(tmp, **kw); os.replace(tmp, path)
