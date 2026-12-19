"""EGB: evidence-gated belief on a teacher's ensemble (FINAL PROMPT B2 "EGB", items a-e). CPU only.

    python egb.py --teacher A0|STEPB2M --point 0|2|8 [--seeds 0,1,2] [--quick]

(a) features per scored pin k (role 2, valid at turn and return, as harness.score_item): q (weighted share of members that
    moved it; harness rule), qf (share that toppled it), s (survivor / mover: v3.curve.split), d (distance at the last look
    frame to the nearest OTHER body (role 1 or 2) seen moving in the look = harness.outcome(first valid look pose, last
    valid look pose) moved; 1 m if none; floor 1 mm), f (frames left = time_away_registered - point).
(b) p* = sigmoid(a_s + b_s logit(q) + c_s log d + e_s log(1+f)); per target (moved: q, fell: qf), per s; ML with L2 1e-3 on
    all four coefficients (sum of log-loss + 1e-3 |w|^2, Newton); q clipped to [1e-3, 1-1e-3]; cross-fit over the 5 layout
    folds (folds_by_layout_177_minimal.json): a recording is predicted by the fit on the other four folds only.
    Also here: T recalibrated = cross-fitted Platt (sigmoid(a + b logit q), all pins of the point pooled), per target.
(c) joint samples by ensemble copula coupling, see build_item(). (d) at +0 every pin is a survivor (curve.split does so).
(e) harness forecast format, N 1000, equal weights; rows EGB-T (teacher A0) and EGB-L (teacher STEPB2M); seeds 0, 1, 2.
Outputs: oov2/T2/egb/features_<teacher>_p<point>.json, oov2/T2/egb/<ROW>_s<seed>/p<point>/<item>.npz + _egb_log.json.
"""
import argparse, json, os, re, sys, time, zlib, hashlib
import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
sys.path.insert(1, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/setup/gs_physics')
from v3 import harness as H, curve as C  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
RC = '/pscratch/sd/b/bobby/rfr_b/deps/stage0_v3/ROLEFIX_CANDIDATE'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'
# T8 (decision.md C65): the development inputs root. Default = the pre-fix pieces (pre-fix development scripts keep reproducing the
# pre-fix tables); BTS_DEV_RUNS=<root> (the fixed inputs deps/stage0_v3/ROLEFIX_T8) selects the recomputation: its run_p{k}_pieceNN/
# {seen,sealed,forecasts/A0} and A0FIX/p{k}/ (curve set unchanged, from RC). STEPB2M always from RC (not recomputed).
DEV_RUNS = os.environ.get('BTS_DEV_RUNS', RC)
LOOK = {0: 3, 2: 5, 8: 11}
N = 1000
L2 = 1e-3
ROWNAME = {'A0': 'EGB-T', 'STEPB2M': 'EGB-L', 'A0FIX': 'EGB-F'}   # EGB-F: session B, methods/c_fixegb.md (M5)


def items_for(point):
    """scene -> (item name, seen path, sealed path, teacher paths) from the 16 pieces of the curve run at this point."""
    cset = json.load(open(RC + '/curve_set_candidate.json'))['sequences']
    out = {}
    for i in range(16):
        run = DEV_RUNS + '/run_p%d_piece%02d' % (point, i)
        for it in json.load(open(run + '/seen/index.json'))['items']:
            if it['L'] != LOOK[point] or it['scene'] not in cset:
                continue
            s = it['scene']
            assert '/train/' in s, s
            out[s] = dict(item=it['item'], seen=run + '/seen/' + it['file'], sealed=run + '/sealed/' + s.replace('/', '__') + '.npz',
                          A0=run + '/forecasts/A0/' + it['item'] + '.npz',
                          STEPB2M=RC + '/run_p%d_modelb/forecasts/STEPB2M/' % point + it['item'] + '.npz',
                          A0FIX=(OO + '/T1/rows/A0FIX/p%d/' if DEV_RUNS == RC else DEV_RUNS + '/A0FIX/p%d/') % point + it['item'] + '.npz',
                          left=cset[s]['time_away_registered'] - point)
    assert set(out) == set(cset), (len(out), len(cset))
    return out


def set_hash(scenes):
    return hashlib.sha256('\n'.join(sorted(scenes)).encode()).hexdigest()[:16]


def last_valid(g, k):
    ok = np.where(g['valid'][:, k])[0]
    return (g['position'][ok[-1], k], g['quaternion'][ok[-1], k]) if len(ok) else (None, None)


def seen_moving(g):
    """objects of role 1 or 2 that moved within the look (harness rule between first and last valid look pose)"""
    mv = []
    for k in range(g['position'].shape[1]):
        if g['role'][k] not in (1, 2):
            continue
        ok = np.where(g['valid'][:, k])[0]
        if len(ok) < 2:
            continue
        y, _, _ = H.outcome(g['position'][ok[0], k], g['quaternion'][ok[0], k], g['position'][ok[-1], k], g['quaternion'][ok[-1], k])
        if y:
            mv.append(k)
    return mv


def features(teacher, point, quick=False):
    its = items_for(point)
    folds = json.load(open(FOLDS))['fold']
    floor = H.d_floor()
    rows = []
    scenes = sorted(its)
    if quick:
        scenes = scenes[:6]
    for s in scenes:
        it = its[s]
        g = dict(np.load(it['seen']))
        truth = dict(np.load(it['sealed']))
        assert list(truth['object_ids']) == list(g['object_ids'])
        fc = np.load(it[teacher])
        sc = {r['object']: r for r in H.score_item(fc, truth, floor)}
        vis, fall = C.split(g, truth, point)
        mv = seen_moving(g)
        for k in range(len(truth['role'])):
            o = int(truth['object_ids'][k])
            if truth['role'][k] != 2 or o not in sc:
                continue
            pk, _ = last_valid(g, k)
            ds = []
            for j in mv:
                if j == k:
                    continue
                pj, _ = last_valid(g, j)
                if pk is not None and pj is not None:
                    ds.append(float(np.linalg.norm(pk - pj)))
            d = max(min(ds), 1e-3) if ds else 1.0
            r = sc[o]
            rows.append(dict(scene=s, object=o, col=k, fold=int(folds[s]), s='mover' if vis[k] else 'survivor',
                             q=r['p'], qf=r['p_fell'], d=d, f=int(it['left']), y=r['outcome'], yf=r['fell']))
    return its, rows


def design(rows, key):
    q = np.clip(np.array([r[key] for r in rows], float), 1e-3, 1 - 1e-3)
    return np.column_stack([np.ones(len(rows)), np.log(q / (1 - q)), np.log([r['d'] for r in rows]), np.log1p([r['f'] for r in rows])])


def fit_logit(X, y, l2=L2, iters=100):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) + 2 * l2 * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + 2 * l2 * np.eye(X.shape[1])
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def crossfit(rows):
    """adds p_star (moved), pf_star (fell), p_platt, pf_platt to each row; returns the fitted coefficients per fold"""
    coefs = {}
    for tgt, qk, yk, out in (('moved', 'q', 'y', 'p_star'), ('fell', 'qf', 'yf', 'pf_star')):
        for fo in sorted({r['fold'] for r in rows}):
            test = [r for r in rows if r['fold'] == fo]
            train = [r for r in rows if r['fold'] != fo]
            assert not any(r['fold'] == fo for r in train)          # guard B4: no recording predicted by a fit containing its fold
            for s in ('survivor', 'mover'):
                te = [r for r in test if r['s'] == s]
                tr = [r for r in train if r['s'] == s]
                if not te:
                    continue
                w = fit_logit(design(tr, qk), np.array([r[yk] for r in tr], float))
                coefs['%s|%s|fold%d' % (tgt, s, fo)] = dict(w=w.tolist(), n_train=len(tr), pos_train=int(sum(r[yk] for r in tr)))
                pt = 1 / (1 + np.exp(-(design(te, qk) @ w)))
                for r, p in zip(te, pt):
                    r[out] = float(p)
            # Platt: all pins pooled, logit(q) only
            Xtr = design(train, qk)[:, :2]
            w = fit_logit(Xtr, np.array([r[yk] for r in train], float))
            coefs['platt|%s|fold%d' % (tgt, fo)] = dict(w=w.tolist(), n_train=len(train))
            pt = 1 / (1 + np.exp(-(design(test, qk)[:, :2] @ w)))
            for r, p in zip(test, pt):
                r[out.replace('star', 'platt')] = float(p)
    for r in rows:
        for k in ('p_star', 'pf_star', 'p_platt', 'pf_platt'):
            assert 0 <= r[k] <= 1, (k, r)
    return coefs


# ------------------------------------------------------------------------------------------------- donor (fallen pose)
class Donor:
    def __init__(self, g):
        import forecaster as FC
        from scenes import _quat_to_R, _R_to_quat
        import validity as V
        self.V, self.q2R, self.R2q = V, _quat_to_R, _R_to_quat
        (self.scene, self.obs), why = FC.from_seen(g, pin_radius='belly90', ball_radius='const')
        self.ok = why == 'ok'
        if not self.ok:
            return
        self.R = np.array(self.scene['R_scene_to_world']); self.o = np.array(self.scene['origin_world'])
        self.B = self.scene['bodies']
        self.col2b = {b['column']: j for j, b in enumerate(self.B)}
        sh, va = [], []
        for b in self.B:
            if b['shape'] == 'sphere':
                sh.append([0, b['size'][0], 2 * b['size'][0]]); va.append(True)
            elif b['shape'] == 'capsule':
                sh.append([1, b['size'][0], b['size'][1] + 2 * b['size'][0]]); va.append(True)
            else:
                sh.append([1, 0.01, 0.02]); va.append(False)
        self.shape, self.valid = np.array(sh, float), np.array(va)

    def to_scene(self, P, Q):
        n = len(self.B)
        ps, qs = np.zeros((n, 3)), np.zeros((n, 4))
        for j, b in enumerate(self.B):
            k = b['column']
            dR = self.q2R(Q[k]) @ np.asarray(b['Rrel_ref']).T
            cw = P[k] + dR @ (np.asarray(b['c_ref_w']) - np.asarray(b['p_ref']))
            ps[j] = (cw - self.o) @ self.R
            qs[j] = self.R2q(self.R.T @ dR @ self.R @ np.asarray(b['Rb_ref_s']))
        return ps, qs

    def lying(self, P, Q, k, p_last, q_last, q_turn, rng, tries=8):
        """a pose of pin column k lying on the table at its last seen xy, random azimuth; None if no try passes"""
        if not self.ok or k not in self.col2b:
            return None
        j = self.col2b[k]; b = self.B[j]
        ps, qs = self.to_scene(P, Q)
        pl, _ = self.to_scene(np.where(np.arange(len(P))[:, None] == k, p_last, P), np.where(np.arange(len(Q))[:, None] == k, q_last, Q))
        r = b['size'][0]
        for _ in range(tries):
            az = rng.uniform(0, 2 * np.pi)
            ca, sa = np.cos(az), np.sin(az)
            Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]); Ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
            Rb = Rz @ Ry
            ps2, qs2 = ps.copy(), qs.copy()
            ps2[j] = [pl[j][0], pl[j][1], r]; qs2[j] = self.R2q(Rb)
            ok, why = self.V.check_state(ps2, qs2, self.shape, self.valid, final=True)
            bad = False
            for w_ in why:
                nums = [int(x) for x in re.findall(r'(\d+)-(\d+)', w_)[0]] if 'interpenetration' in w_ else [int(re.findall(r' (\d+) ', w_ + ' ')[0])]
                if j in nums:
                    bad = True
            if bad:
                continue
            dR = self.R @ (Rb @ np.asarray(b['Rb_ref_s']).T) @ self.R.T
            cw = ps2[j] @ self.R.T + self.o
            Pk = cw - dR @ (np.asarray(b['c_ref_w']) - np.asarray(b['p_ref']))
            Qk = self.R2q(dR @ np.asarray(b['Rrel_ref']))
            if H.tilt_deg(q_turn, Qk) <= H.TILT_DEG:
                continue
            return Pk, Qk
        return None


# ------------------------------------------------------------------------------------------------- ECC samples
def resample(fc, rng):
    w = np.asarray(fc['weight'], float); w = w / w.sum()
    P, Q = np.asarray(fc['position'], float), np.asarray(fc['quaternion'], float)
    if len(w) == N and np.allclose(w, 1.0 / N):
        return P.copy(), Q.copy()
    u = (rng.uniform() + np.arange(N)) / N
    idx = np.minimum(np.searchsorted(np.cumsum(w), u), len(w) - 1)
    return P[idx].copy(), Q[idx].copy()


def build_item(it, rows, teacher, seed, donor_cache):
    """rows: the feature rows of this scene (with p_star, pf_star). Returns (P, Q, log)."""
    g = dict(np.load(it['seen'])); truth = dict(np.load(it['sealed']))
    rng = np.random.default_rng([seed, zlib.crc32(it['item'].encode())])
    P0, Q0 = resample(np.load(it[teacher]), rng)
    P, Q = P0.copy(), Q0.copy()
    Pt, Qt = truth['turn_position'], truth['turn_quaternion']
    K = P.shape[1]
    ymat = np.zeros((N, K), bool)
    for k in range(K):
        if truth['role'][k] == 2 and truth['turn_valid'][k]:
            ymat[:, k] = H.outcome(Pt[k][None], Qt[k][None], P0[:, k], Q0[:, k])[0] > 0
    nmoved = ymat.sum(1)
    log = []
    for r in rows:
        k = r['col']
        y, disp, tilt = H.outcome(Pt[k][None], Qt[k][None], P0[:, k], Q0[:, k])
        y = y > 0; fl = tilt > H.TILT_DEG
        if disp.max() < 1e-9:
            order = sorted(range(N), key=lambda i: (-nmoved[i], i))
        else:
            order = sorted(range(N), key=lambda i: (-disp[i], i))
        nm, nf = int(round(r['p_star'] * N)), int(round(r['pf_star'] * N))
        ex = []
        if nf > nm:
            ex.append('fell share above moved share: moved set raised to the fell set')
            nm = nf
        Em, Ef = set(order[:nm]), set(order[:nf])
        pl, ql = last_valid(g, k)
        if pl is None:
            pl, ql = Pt[k], Qt[k]
        A = [i for i in range(N) if y[i] and not fl[i]]          # raw members: moved, not toppled
        Bm = [i for i in range(N) if y[i]]                         # raw members: moved
        F = [i for i in range(N) if fl[i]]                         # raw members: toppled
        n_donor = n_donor_fail = n_none = n_fallen_used = 0
        for i in range(N):
            if i in Ef:
                if fl[i]:
                    continue
                if F:
                    j = F[rng.integers(len(F))]; P[i, k], Q[i, k] = P0[j, k], Q0[j, k]; continue
                key = it['item']                                   # one scene per item (same result as one per pin)
                if key not in donor_cache:
                    donor_cache.clear(); donor_cache[key] = Donor(g)
                dn = donor_cache[key].lying(P0[i], Q0[i], k, pl, ql, Qt[k], rng)
                if dn is not None:
                    P[i, k], Q[i, k] = dn; n_donor += 1; continue
                n_donor_fail += 1                                  # left unfallen: treated as moved, not toppled
            if i in Em:
                if y[i] and not fl[i]:
                    continue
                if r['s'] == 'mover' and y[i] and i not in Ef and not A:
                    continue
                if A:
                    j = A[rng.integers(len(A))]; P[i, k], Q[i, k] = P0[j, k], Q0[j, k]
                elif Bm:
                    j = Bm[rng.integers(len(Bm))]; P[i, k], Q[i, k] = P0[j, k], Q0[j, k]; n_fallen_used += 1
                else:
                    P[i, k], Q[i, k] = pl, ql; n_none += 1
            else:
                if r['s'] == 'survivor':
                    P[i, k], Q[i, k] = pl, ql
                elif fl[i] and i not in Ef:
                    # mover outside the moved set: never set back to 'not moved'; but not toppled outside the fell set
                    if A:
                        j = A[rng.integers(len(A))]; P[i, k], Q[i, k] = P0[j, k], Q0[j, k]
                    else:
                        P[i, k], Q[i, k] = pl, ql
                # else: mover outside the moved set keeps its raw pose (never set back to 'not moved')
        y2, _, t2 = H.outcome(Pt[k][None], Qt[k][None], P[:, k], Q[:, k])
        sh_m, sh_f = float(np.mean(y2 > 0)), float(np.mean(t2 > H.TILT_DEG))
        if n_none:
            ex.append('no raw member moved it: kept at its last seen pose in %d members' % n_none)
        if n_donor_fail:
            ex.append('donor lying pose failed the validity check 8 times in %d members: left unfallen' % n_donor_fail)
        if n_fallen_used:
            ex.append('no raw member moved it without toppling: a toppled pose used in %d members' % n_fallen_used)
        tol = 1.0 / N + 0.002
        ok_m, ok_f = abs(sh_m - r['p_star']) <= tol, abs(sh_f - r['pf_star']) <= tol
        if (not ok_m or not ok_f) and not ex:
            ex.append('mover: never set back to not moved (rule c): share above p*' if r['s'] == 'mover' and sh_m > r['p_star'] else 'share off p* with no logged cause')
        log.append(dict(object=r['object'], s=r['s'], q=r['q'], qf=r['qf'], p_star=r['p_star'], pf_star=r['pf_star'],
                        share_moved=sh_m, share_fell=sh_f, ok_moved=ok_m, ok_fell=ok_f, exceptions=ex, donors=n_donor,
                        changed_members=int(np.any(np.abs(P[:, k] - P0[:, k]) > 0, axis=1).sum())))
    return P, Q, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--teacher', required=True, choices=['A0', 'STEPB2M', 'A0FIX'])
    ap.add_argument('--point', type=int, required=True, choices=[0, 2, 8])
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    base = OO + ('/T2/egb_quick' if a.quick else '/T2/egb')
    os.makedirs(base, exist_ok=True)
    its, rows = features(a.teacher, a.point, a.quick)
    coefs = crossfit(rows)
    scenes = sorted({r['scene'] for r in rows})
    json.dump(dict(teacher=a.teacher, point=a.point, set_hash=set_hash(its), n_scenes=len(scenes), n_pins=len(rows), coefs=coefs,
                   rows=rows, folds_file=FOLDS, seconds=time.time() - t0),
              open(base + '/features_%s_p%d.json' % (a.teacher, a.point), 'w'), indent=0)
    print('features', a.teacher, a.point, 'pins', len(rows), 'set hash', set_hash(its), '%.0fs' % (time.time() - t0), flush=True)
    for seed in [int(x) for x in a.seeds.split(',')]:
        out = base + '/%s_s%d/p%d' % (ROWNAME[a.teacher], seed, a.point)
        os.makedirs(out, exist_ok=True)
        allog, cache = {}, {}
        for s in scenes:
            it = its[s]
            P, Q, lg = build_item(it, [r for r in rows if r['scene'] == s], a.teacher, seed, cache)
            np.savez(out + '/' + it['item'] + '.npz', position=P, quaternion=Q, weight=np.full(N, 1.0 / N))
            allog[it['item']] = lg
        n_ex = sum(1 for v in allog.values() for r in v if r['exceptions'])
        n_bad = sum(1 for v in allog.values() for r in v if not (r['ok_moved'] and r['ok_fell']) and not r['exceptions'])
        changed = sum(r['changed_members'] for v in allog.values() for r in v if r['s'] == 'survivor')
        guard = dict(survivor_poses_changed=changed, void_zero_difference=changed == 0, shares_off_without_logged_cause=n_bad,
                     pins_with_logged_exceptions=n_ex, set_hash=set_hash(its))
        json.dump(dict(teacher=a.teacher, point=a.point, seed=seed, guard=guard, items=allog), open(out + '/_egb_log.json', 'w'), indent=0)
        print('seed', seed, 'guard', guard, '%.0fs' % (time.time() - t0), flush=True)
    print('FINISHED')


if __name__ == '__main__':
    main()
