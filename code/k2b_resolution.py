"""CARD K2b (commander's card, Dec 18; rule and arms of DIRECTIONS_1218.md CARD K2): single pins (part A) and whole outcomes (part B)
on the method's real inputs (teacher A0 under BTS_DEV_RUNS=deps/stage0_v3/ROLEFIX_T8, gate rows devfix/oo/sys/belief3/features_A0_p*.json).
EXPLORATORY, development only, CPU, one process. Readings fixed before computing: probes/k2b/BARS_k2b.md. All numbers UNVERIFIED.
Feature code, models, crossfit and bootstrap helpers copied from code/k2_resolution.py (K2 ran on A0FIX; context only).
    PYTHONPATH= BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8 $B/env/rfr/bin/python code/k2b_resolution.py prep   -> probes/k2b/prep.pkl
                                                                                                   ... geo    -> probes/k2b/geo_p0.pkl
                                                                                                   ... table  -> tables/k2b_*.csv
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import copy, json, pickle, sys, time, warnings
import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
DATA = OO + '/devfix/oo'
OUT = OO + '/probes/k2b'
TAB = OO + '/tables'
sys.path.insert(0, OO + '/code')
import egb as E                      # noqa: E402
assert E.DEV_RUNS == B + '/deps/stage0_v3/ROLEFIX_T8', 'set BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8'
FPS = 30.0
NB = 10000
GOLD = {0: .3651, 2: .5635}
KS = (1, 4, 16)
ARMS = ['GEO-TRUE', 'GEO-EST', 'GEO-TRUE+q', 'GEO-EST+q', 'SHARE', 'GATE']
MODELS = ['logit', 'trees']


def feat_path(k):
    return DATA + '/sys/belief3/features_A0_p%d.json' % k


def safe_write(path, text, mode='w'):
    assert not os.path.exists(path), 'refuse to overwrite ' + path
    with open(path, mode) as fh:
        fh.write(text)


def safe_pickle(obj, path):
    assert not os.path.exists(path), 'refuse to overwrite ' + path
    pickle.dump(obj, open(path, 'wb'))


def dev_ids():
    ids = []
    for f in range(5):
        ids += [l.strip() for l in open(OO + '/devfix/recordings_fold%d.txt' % f) if l.strip()]
    assert len(ids) == len(set(ids)) == 126
    rr = set(json.load(open(OO + '/T3/readout_real.json'))['frames'])
    assert set(ids) <= rr and len(rr) == 126, 'ids not in readout_real'
    return sorted(ids)


# ================================================================================================= stage prep (golden + inputs)
def stage_prep():
    t0 = time.time()
    import night_e1_e2 as N            # sets SM.OO = devfix/oo on import; imports only, its main() is not called
    import sys_belief_m as SM
    import pr8_sampler as P8
    assert SM.OO == DATA
    ids = dev_ids()
    keep = {}
    for k in (0, 2):
        R = SM.run_point(k)
        recs = sorted(R)
        assert recs == ids, 'run_point recordings != fold ids'
        cov4 = np.array([float((R[s]['M'][R[s]['D'][('SYS-M', 4)]][:, R[s]['sel']] == R[s]['y'][R[s]['sel']][None]).all(1).any()) for s in recs])
        G6s = N.build_g6(k)
        for s in recs:
            G6 = G6s[s][0]
            assert np.array_equal(P8.take(G6, range(len(G6)), 4)[0], R[s]['D'][('SYS-M', 4)]), s
        nsel = sum(int((R[s]['sel'] & R[s]['und']).sum()) for s in recs)
        npos = sum(int(R[s]['y'][R[s]['sel'] & R[s]['und']].sum()) for s in recs)
        print('GOLDEN +%d: recordings %d, scored not-seen-moving pins %d (moved %d), S6 coverage@4 %.4f (target %.4f), take==stored 126/126 (%.0fs)'
              % (k, len(recs), nsel, npos, cov4.mean(), GOLD[k], time.time() - t0), flush=True)
        if abs(cov4.mean() - GOLD[k]) >= 5e-5 or len(recs) != 126:
            sys.exit('GOLDEN FAILED at +%d: stop' % k)
        if k == 0 and (nsel != 1007 or npos != 399):
            sys.exit('GOLDEN FAILED pins at +0: %d / %d' % (nsel, npos))
        if k == 0:
            for s in recs:
                r = R[s]
                keep[s] = dict(item=r['item'], objs=list(r['objs']), y=r['y'].copy(), sel=r['sel'].copy(), vis=r['vis'].copy(),
                               und=r['und'].copy(), M=r['M'].copy(), w=r['w'].copy(), G6=[np.asarray(m) for m in G6s[s][0]],
                               D4=np.asarray(R[s]['D'][('SYS-M', 4)]))
        del R, G6s
    # gate-row checks at +0 (copy; egb.crossfit mutates rows)
    Fj = json.load(open(feat_path(0)))
    rows = Fj['rows']
    mx = 0.0
    for r in rows:
        w = Fj['coefs']['platt|moved|fold%d' % r['fold']]['w']
        qq = np.clip(r['q'], 1e-3, 1 - 1e-3)
        mx = max(mx, abs(1 / (1 + np.exp(-(w[0] + w[1] * np.log(qq / (1 - qq))))) - r['p_platt']))
    cp = copy.deepcopy(rows)
    for r in cp:
        for kk in ('p_star', 'pf_star', 'p_platt', 'pf_platt'):
            r.pop(kk, None)
    E.crossfit(cp)
    d_star = max(abs(a['p_star'] - b['p_star']) for a, b in zip(rows, cp))
    d_platt = max(abs(a['p_platt'] - b['p_platt']) for a, b in zip(rows, cp))
    print('checks +0: p_platt from stored coefs max diff %.3g; egb.crossfit refit p_star max diff %.3g, p_platt %.3g' % (mx, d_star, d_platt))
    safe_pickle(dict(keep=keep, rows=rows, checks=dict(platt_coef=mx, refit_star=d_star, refit_platt=d_platt)), OUT + '/prep.pkl')
    print('prep FINISHED %.0fs' % (time.time() - t0), flush=True)


# ================================================================================================= geometry (copied from k2_resolution.py)
def feats(ball_xy, vel_xy, pins_xy, r_ball, r_pin):
    """pins_xy: dict k -> xy. returns dict k -> feature vector (K2 GEO_NAMES order)"""
    sp = float(np.linalg.norm(vel_xy)); u = vel_xy / sp if sp > 1e-12 else np.zeros(2)
    hd = np.arctan2(vel_xy[1], vel_xy[0])
    W = r_ball + r_pin
    ks = sorted(pins_xy)
    al = {k: float((pins_xy[k] - ball_xy) @ u) for k in ks}
    pe = {k: float(np.linalg.norm((pins_xy[k] - ball_xy) - al[k] * u)) for k in ks}
    cor = sorted([k for k in ks if al[k] > 0 and pe[k] < W], key=lambda k: al[k])
    out = {}
    for k in ks:
        n_ahead = sum(1 for j in ks if j != k and 0 < al[j] < al[k] and pe[j] < W)
        oth = [float(np.linalg.norm(pins_xy[j] - pins_xy[k])) for j in ks if j != k]
        nn = min(oth) if oth else 1.0
        if cor:
            first = cor[0]
        else:
            fw = [j for j in ks if al[j] > 0]
            first = min(fw, key=lambda j: pe[j]) if fw else None
        dfirst = 1.0 if first is None else float(np.linalg.norm(pins_xy[first] - pins_xy[k]))
        rank = cor.index(k) + 1 if k in cor else len(cor) + 1
        out[k] = [al[k], pe[k], sp, np.cos(hd), np.sin(hd), float(n_ahead), nn, dfirst, float(rank)]
    return out


NEUTRAL = [0.0, 1.0, None, None, None, 0.0, 1.0, 1.0, 99.0]


def fill(fd, k):
    if k in fd:
        return fd[k], 0
    sp = next(iter(fd.values()))[2:5] if fd else [0.0, 1.0, 0.0]
    x = list(NEUTRAL); x[2:5] = sp
    return x, 1


def rec_features(s, it):
    """returns (ftrue or None, fest, info); gt_state assertion caught (BARS A1.1)"""
    import pr2_run as P2
    g = dict(np.load(it['seen'], allow_pickle=True)); g['scene'] = ''
    res, why = P2.FC.from_seen(g, pin_radius='belly90', ball_radius='const')
    assert res is not None, why
    scene, _ = res
    Rm = np.array(scene['R_scene_to_world']); o = np.array(scene['origin_world'])
    to_s = lambda p: (p - o) @ Rm
    bodies = scene['bodies']
    mover = [b for b in bodies if b['role'] == 'mover']; assert len(mover) == 1
    r_ball = float(mover[0]['size'][0])
    rp = {float(b['size'][0]) for b in bodies if b['role'] == 'object'}; assert len(rp) == 1, rp
    r_pin = rp.pop()
    col2body = {b['column']: j for j, b in enumerate(bodies)}
    info = dict(scene=s)
    # ---- GEO-EST: pr5_gate.g2_features lines (coef / v / bl), then the scene frame (K2 BARS R5)
    role = g['role']
    b = int(np.where(role == 1)[0][0])
    ok = np.where(g['valid'][:, b])[0]
    t = g['frames'][ok].astype(float)
    A = np.column_stack([np.ones(len(t)), t])
    coef, *_ = np.linalg.lstsq(A, g['position'][ok, b], rcond=None)
    v = coef[1]
    bl = coef[0] + v * float(g['frames'][-1])
    mb = bodies[col2body[b]]
    bl_s = to_s(bl + (mb['c_ref_w'] - mb['p_ref']))
    v_s = (v @ Rm) * FPS
    est_pins = {}
    for k in range(len(role)):
        if role[k] != 2 or k not in col2body:
            continue
        p, q = E.last_valid(g, k)
        if p is None:
            continue
        bb = bodies[col2body[k]]
        dR = P2.FC._quat_to_R(q) @ bb['Rrel_ref'].T
        est_pins[k] = to_s(p + dR @ (bb['c_ref_w'] - bb['p_ref']))[:2]
    fest = feats(bl_s[:2], v_s[:2], est_pins, r_ball, r_pin)
    # ---- GEO-TRUE (oracle): gt_state
    try:
        gt = P2.gt_state(s, g, scene)
    except AssertionError as ex:
        info['gt_drop'] = repr(ex)
        return None, fest, info
    true_pins = {bodies[j]['column']: np.asarray(v[0])[:2] for j, v in gt['pins'].items()}
    ftrue = feats(np.asarray(gt['ball_pos'])[:2], np.asarray(gt['ball_vel'])[:2], true_pins, r_ball, r_pin)
    info.update(gt_ball_frames=list(gt['ball_frames']), t_turn_frame=gt['t_turn_frame'],
                post_turn_frames=int(sum(f > gt['t_turn_frame'] for f in gt['ball_frames'])))
    common = set(true_pins) & set(est_pins)
    info['max_pin_xy_true_minus_est'] = max(float(np.linalg.norm(true_pins[k] - est_pins[k])) for k in common) if common else np.nan
    info['pin_sets_equal'] = set(true_pins) == set(est_pins)
    info['ball_pos_true_minus_est'] = float(np.linalg.norm(np.asarray(gt['ball_pos'])[:2] - bl_s[:2]))
    info['heading_true_minus_est_deg'] = float(np.degrees(np.angle(np.exp(1j * (np.arctan2(gt['ball_vel'][1], gt['ball_vel'][0])
                                                                                - np.arctan2(v_s[1], v_s[0]))))))
    info['speed_true'] = float(np.linalg.norm(gt['ball_vel'][:2])); info['speed_est'] = float(np.linalg.norm(v_s[:2]))
    return ftrue, fest, info


class Logit:
    def fit(self, X, y, fold):
        from sklearn.linear_model import LogisticRegression
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        self.m = LogisticRegression(C=1.0, max_iter=5000).fit((X - self.mu) / self.sd, y)
        self.choice = None
        return self

    def predict(self, X):
        return self.m.predict_proba((X - self.mu) / self.sd)[:, 1]


def _hgb(d):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=d, learning_rate=0.1, max_iter=100, early_stopping=False, random_state=0)


def logloss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Trees:
    def fit(self, X, y, fold):
        best = None
        for d in (1, 2, 3):
            ll = []
            for i in sorted(set(fold)):
                a, b = fold != i, fold == i
                if len(set(y[a])) < 2:
                    continue
                ll.append(logloss(_hgb(d).fit(X[a], y[a]).predict_proba(X[b])[:, 1], y[b]))
            m = float(np.mean(ll))
            if best is None or m < best[0]:
                best = (m, d)
        self.choice = best[1]
        self.m = _hgb(best[1]).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


def crossfit(cls, X, y, fold):
    g = np.full(len(y), np.nan); ch = {}
    for j in range(5):
        tr, te = fold != j, fold == j
        assert not np.any(fold[tr] == j)
        m = cls().fit(X[tr], y[tr], fold[tr])
        g[te] = m.predict(X[te]); ch[j] = m.choice
    return g, ch


# ================================================================================================= stage geo (+0 only)
def stage_geo():
    t0 = time.time()
    P = pickle.load(open(OUT + '/prep.pkl', 'rb'))
    keep, rows = P['keep'], P['rows']
    ids = dev_ids()
    its = E.items_for(0)
    assert set(ids) <= set(its)
    rmap = {(r['scene'], int(r['object'])): r for r in rows}
    geo, infos, drops = {}, [], {}
    for s in ids:
        ft, fe, inf = rec_features(s, its[s])
        geo[s] = (ft, fe); infos.append(inf)
        if ft is None:
            drops[s] = inf['gt_drop']
    # pin set = scored & not seen moving (RA1), in each recording's feature-row order (A1.3)
    sel = []
    for s in ids:
        kp = keep[s]
        for i, o in enumerate(kp['objs']):
            if kp['sel'][i] and kp['und'][i]:
                r = rmap[(s, o)]
                assert int(r['y']) == int(kp['y'][i])
                sel.append(r)
    nunscored = sum(int((~keep[s]['sel']).sum() > 0) for s in ids)
    Xe, Xt, nm_e, nm_t = [], [], 0, 0
    for r in sel:
        ft, fe = geo[r['scene']]
        b, m2 = fill(fe, r['col']); Xe.append(b); nm_e += m2
        if ft is not None:
            a, m1 = fill(ft, r['col']); Xt.append(a); nm_t += m1
        else:
            Xt.append([np.nan] * 9)
    Xt, Xe = np.array(Xt, float), np.array(Xe, float)
    q = np.clip(np.array([r['q'] for r in sel]), 1e-3, 1 - 1e-3); lq = np.log(q / (1 - q))[:, None]
    y = np.array([r['y'] for r in sel], float)
    fold = np.array([r['fold'] for r in sel]); scene = np.array([r['scene'] for r in sel])
    obj = np.array([int(r['object']) for r in sel])
    okA = np.array([geo[s][0] is not None for s in scene])          # part-A population (RA5)
    print('geo +0: recs %d, gt_state drops %d, pins %d (moved %d), part-A pins %d, geo-missing true %d est %d, recs with an unscored pin %d (%.0fs)'
          % (len(ids), len(drops), len(y), int(y.sum()), int(okA.sum()), nm_t, nm_e, nunscored, time.time() - t0), flush=True)
    Xs = {'GEO-TRUE': Xt, 'GEO-EST': Xe, 'GEO-TRUE+q': np.hstack([Xt, lq]), 'GEO-EST+q': np.hstack([Xe, lq])}
    res = dict(point=0, keys=list(zip(scene.tolist(), obj.tolist())), y=y, fold=fold, scene=scene, okA=okA, drops=drops, infos=infos,
               nmiss_true=nm_t, nmiss_est=nm_e, n_recs_unscored_pin=nunscored, pred={}, choice={}, leak={},
               SHARE=np.array([r['p_platt'] for r in sel]), GATE=np.array([r['p_star'] for r in sel]), q=np.exp(lq[:, 0]) / (1 + np.exp(lq[:, 0])))
    yp_all = y.copy()
    for arm, X in Xs.items():
        for mn, cls in (('logit', Logit), ('trees', Trees)):
            t1 = time.time()
            m = okA
            Xm, ym, fm = X[m], y[m], fold[m]
            f0 = np.where(fm == 0)[0]
            yp = ym.copy(); yp[f0] = ym[f0][np.random.default_rng(0).permutation(len(f0))]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                gpred, ch = crossfit(cls, Xm, ym, fm)
                gp, _ = crossfit(cls, Xm, yp, fm)
            full = np.full(len(y), np.nan); full[m] = gpred
            res['pred'][(arm, mn)] = full; res['choice'][(arm, mn)] = ch
            res['leak'][(arm, mn)] = dict(max_abs_change_fold0=float(np.abs(gp[f0] - gpred[f0]).max()), n_labels_changed=int((yp[f0] != ym[f0]).sum()),
                                          max_abs_change_other=float(np.abs(gp[fm != 0] - gpred[fm != 0]).max()))
            print('%s %s choice %s leak %s (%.0fs)' % (arm, mn, ch, res['leak'][(arm, mn)], time.time() - t1), flush=True)
    # INDEP-GEO probabilities on all recordings (A1.1): GEO-EST logistic cross-fitted on every pin with GEO-EST features
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res['GEO_EST_all'], _ = crossfit(Logit, Xe, y, fold)
    if okA.all():
        assert np.allclose(res['GEO_EST_all'], res['pred'][('GEO-EST', 'logit')])
    safe_pickle(res, OUT + '/geo_p0.pkl')
    print('geo FINISHED %.0fs' % (time.time() - t0), flush=True)


# ================================================================================================= helpers for the table
BINS = np.linspace(0, 1, 11)


def boot_setup(scene):
    recs = sorted(set(scene)); ri = {s: i for i, s in enumerate(recs)}
    ra = np.array([ri[s] for s in scene])
    idx = np.random.default_rng(0).integers(0, len(recs), size=(NB, len(recs)))
    Cn = np.stack([np.bincount(r, minlength=len(recs)) for r in idx]).astype(float)
    return recs, ra, Cn, idx


def auc_boot(g, y, ra, nrec, Cn):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    Wm = np.zeros((nrec, nrec))
    cmpm = (g[pos][:, None] > g[neg][None]) + 0.5 * (g[pos][:, None] == g[neg][None])
    np.add.at(Wm, (ra[pos][:, None].repeat(len(neg), 1), ra[neg][None].repeat(len(pos), 0)), cmpm)
    npos, nneg = np.bincount(ra[pos], minlength=nrec), np.bincount(ra[neg], minlength=nrec)
    return Wm.sum() / (npos.sum() * nneg.sum()), ((Cn @ Wm) * Cn).sum(1) / ((Cn @ npos) * (Cn @ nneg))


def res_boot(g, y, ra, nrec, Cn):
    b = np.clip(np.digitize(g, BINS[1:-1]), 0, 9)
    N = np.zeros((nrec, 10)); S = np.zeros((nrec, 10))
    np.add.at(N, (ra, b), 1); np.add.at(S, (ra, b), y)

    def rs(n, s):
        tot = n.sum(-1, keepdims=True); yb = s.sum(-1, keepdims=True) / tot
        with np.errstate(invalid='ignore', divide='ignore'):
            yk = np.where(n > 0, s / np.maximum(n, 1e-300), 0.0)
        return ((n / tot) * (yk - yb) ** 2).sum(-1)
    return float(rs(N.sum(0)[None], S.sum(0)[None])[0]), rs(Cn @ N, Cn @ S)


def ci(b):
    return float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def kbest(p, K):
    """exact K most probable moved-sets under independence (BARS RB2); returns (list of bool vectors, probs of all sets sum)"""
    n = len(p)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    codes = np.arange(2 ** n)
    bits = ((codes[:, None] >> np.arange(n)[None]) & 1).astype(bool)
    lp = np.where(bits, np.log(p)[None], np.log(1 - p)[None]).sum(1)
    mapv = p > 0.5
    flips = bits != mapv[None]
    nfl = flips.sum(1)
    keys = []
    for c in codes:
        keys.append((-round(float(lp[c]), 12), int(nfl[c]), tuple(np.where(flips[c])[0].tolist())))
    order = sorted(codes.tolist(), key=lambda c: keys[c])
    tot = float(np.exp(lp).sum())
    out = [bits[c] for c in order[:K]]
    assert np.array_equal(out[0], mapv) or abs(lp[order[0]] - lp[int((mapv.astype(int) << np.arange(n)).sum())]) < 1e-12
    return out, tot


# ================================================================================================= stage table
def stage_table():
    t0 = time.time()
    P = pickle.load(open(OUT + '/prep.pkl', 'rb')); keep = P['keep']
    R = pickle.load(open(OUT + '/geo_p0.pkl', 'rb'))
    ids = dev_ids()
    # ---------------- part A
    lines = ['part,arm,model,metric,value,lo,hi,n_pins,n_pos,n_recs']
    m = R['okA']
    y = R['y'][m]; scene = R['scene'][m]
    recs, ra, Cn, _ = boot_setup(scene); nrec = len(recs)
    npins, npos = len(y), int(y.sum())
    add = lambda arm, mn, met, v, lo, hi: lines.append('A,%s,%s,%s,%.4f,%.4f,%.4f,%d,%d,%d' % (arm, mn, met, v, lo, hi, npins, npos, nrec))
    vals = {('SHARE', '-'): R['SHARE'][m], ('GATE', '-'): R['GATE'][m]}
    vals.update({kk: v[m] for kk, v in R['pred'].items()})
    Aauc, Rs = {}, {}
    for (arm, mn), g in vals.items():
        assert np.isfinite(g).all()
        Aauc[(arm, mn)] = auc_boot(g, y, ra, nrec, Cn); Rs[(arm, mn)] = res_boot(g, y, ra, nrec, Cn)
        add(arm, mn, 'AUC', Aauc[(arm, mn)][0], *ci(Aauc[(arm, mn)][1]))
        add(arm, mn, 'brier_resolution', Rs[(arm, mn)][0], *ci(Rs[(arm, mn)][1]))
    verdict = {}
    for mn in MODELS:
        for arm in ('GEO-TRUE', 'GEO-EST', 'GEO-TRUE+q', 'GEO-EST+q'):
            for base in ('SHARE', 'GATE'):
                d = Aauc[(arm, mn)][0] - Aauc[(base, '-')][0]; lo, hi = ci(Aauc[(arm, mn)][1] - Aauc[(base, '-')][1])
                add(arm + ' - ' + base, mn, 'dAUC', d, lo, hi); verdict[(mn, arm, base)] = (d, lo, hi)
        d = Aauc[('GEO-TRUE+q', mn)][0] - Aauc[('GEO-EST+q', mn)][0]; lo, hi = ci(Aauc[('GEO-TRUE+q', mn)][1] - Aauc[('GEO-EST+q', mn)][1])
        add('GEO-TRUE+q - GEO-EST+q', mn, 'dAUC', d, lo, hi)
    d = Aauc[('GATE', '-')][0] - Aauc[('SHARE', '-')][0]; lo, hi = ci(Aauc[('GATE', '-')][1] - Aauc[('SHARE', '-')][1])
    add('GATE - SHARE', '-', 'dAUC', d, lo, hi)
    for (arm, mn), L in R['leak'].items():
        lines.append('A,%s,%s,leak_max_abs_change_fold0,%.3g,,,,,' % (arm, mn, L['max_abs_change_fold0']))
    for (arm, mn), ch in R['choice'].items():
        if mn == 'trees':
            lines.append('A,%s,%s,depth_per_fold,%s,,,,,' % (arm, mn, '/'.join(str(ch[j]) for j in range(5))))
    infos = [i for i in R['infos'] if 'gt_drop' not in i]
    hd = np.array([abs(i['heading_true_minus_est_deg']) for i in infos]); bp = np.array([i['ball_pos_true_minus_est'] for i in infos])
    for nm, v in (('recordings_dropped_by_gt_state', len(R['drops'])), ('recs_with_post_turn_ball_frame', sum(i['post_turn_frames'] > 0 for i in infos)),
                  ('pins_geo_missing_true_est', '%d/%d' % (R['nmiss_true'], R['nmiss_est'])),
                  ('median_abs_heading_true_minus_est_deg', '%.3f' % np.median(hd)), ('median_ball_pos_true_minus_est_m', '%.4f' % np.median(bp)),
                  ('p90_abs_heading_true_minus_est_deg', '%.3f' % np.percentile(hd, 90)), ('p90_ball_pos_true_minus_est_m', '%.4f' % np.percentile(bp, 90)),
                  ('max_pin_xy_true_minus_est_m', '%.3g' % np.nanmax([i['max_pin_xy_true_minus_est'] for i in infos])),
                  ('pin_sets_equal_all', all(i['pin_sets_equal'] for i in infos)),
                  ('p_platt_from_coefs_maxdiff', '%.3g' % P['checks']['platt_coef']), ('crossfit_refit_p_star_maxdiff', '%.3g' % P['checks']['refit_star']),
                  ('recs_with_unscored_pin', R['n_recs_unscored_pin'])):
        lines.append('A,-,-,%s,%s,,,,,' % (nm, v))
    out = []
    for mn in MODELS:
        t = verdict[(mn, 'GEO-TRUE+q', 'SHARE')]; e = verdict[(mn, 'GEO-EST+q', 'SHARE')]; r = verdict[(mn, 'GEO-EST+q', 'GATE')]
        lim = t[0] < 0.03 or (t[1] <= 0 <= t[2])
        gap = t[0] >= 0.03 and t[1] > 0 and (e[1] <= 0 <= e[2])
        usa = r[0] >= 0.03 and r[1] > 0
        lab = ' + '.join([n for n, f in (('INFORMATION LIMIT', lim), ('BALL-LINE GAP', gap), ('USABLE RESIDUAL', usa)) if f] or ['INCONCLUSIVE'])
        lines.append('A,VERDICT,%s,label,%s,,,,,' % (mn, lab))
        out.append('A %s: TRUE+q-SHARE %+.4f [%+.4f, %+.4f]; EST+q-SHARE %+.4f [%+.4f, %+.4f]; EST+q-GATE %+.4f [%+.4f, %+.4f] -> %s'
                   % ((mn,) + t + e + r + (lab,)))
    for (arm, mn), (v, b) in Aauc.items():
        out.append('A AUC %-11s %-5s %.4f [%.4f, %.4f]' % ((arm, mn, v) + ci(b)))
    out.append('A ball lines: median |heading| diff %.3f deg, median position diff %.4f m, drops %d' % (np.median(hd), np.median(bp), len(R['drops'])))
    safe_write(TAB + '/k2b_resolution.csv', '\n'.join(lines) + '\n')

    # ---------------- part B
    pmap = {}
    for i, key in enumerate(R['keys']):
        pmap[key] = dict(GATE=R['GATE'][i], SHARE=R['SHARE'][i], GEO=R['GEO_EST_all'][i])
    SAMP = ('S6', 'INDEP-GATE', 'INDEP-SHARE', 'INDEP-GEO')
    n = len(ids)
    cov = {(a, K): np.zeros(n) for a in SAMP for K in KS}
    off4 = {a: np.zeros(n) for a in SAMP}; off16 = {a: np.zeros(n) for a in SAMP}; anyoff4 = {a: np.zeros(n) for a in SAMP}
    coveroff = {a: [0, 0] for a in SAMP}
    nu_l, small = [], 0
    import pr8_sampler as P8
    for i, s in enumerate(ids):
        kp = keep[s]
        pins = kp['sel'] & kp['und']
        objs = np.array(kp['objs'])[pins]
        yv = kp['y'][pins].astype(bool)
        Ms = kp['M'][:, pins]
        nu = int(pins.sum()); nu_l.append(nu)
        supp = {x.tobytes() for x in Ms}
        fut = {}
        idx16, _ = P8.take(kp['G6'], range(len(kp['G6'])), 16)
        idx4, _ = P8.take(kp['G6'], range(len(kp['G6'])), 4)
        assert np.array_equal(idx4, kp['D4'])
        fut['S6'] = {K: [Ms[j] for j in P8.take(kp['G6'], range(len(kp['G6'])), K)[0]] for K in KS}
        for a, key in (('INDEP-GATE', 'GATE'), ('INDEP-SHARE', 'SHARE'), ('INDEP-GEO', 'GEO')):
            p = np.array([pmap[(s, int(o))][key] for o in objs])
            L, tot = kbest(p, 16)
            assert abs(tot - 1) < 1e-9
            if 2 ** nu < 16:
                small += a == 'INDEP-GATE'
            fut[a] = {K: L[:K] for K in KS}
        for a in SAMP:
            for K in KS:
                cov[(a, K)][i] = float(any(np.array_equal(f, yv) for f in fut[a][K]))
            o4 = [f.tobytes() not in supp for f in fut[a][4]]
            off4[a][i] = np.mean(o4); anyoff4[a][i] = float(any(o4))
            off16[a][i] = np.mean([f.tobytes() not in supp for f in fut[a][16]])
            if cov[(a, 4)][i]:
                coveroff[a][0] += 1
                coveroff[a][1] += int(yv.tobytes() not in supp)
    idx = np.random.default_rng(0).integers(0, n, size=(NB, n))
    bl = ['part,sampler,K,quantity,value,lo,hi,n_recs,note']
    for a in SAMP:
        for K in KS:
            v = cov[(a, K)]; lo, hi = ci(v[idx].mean(1))
            bl.append('B,%s,%d,coverage,%.4f,%.4f,%.4f,%d,state coverage on scored pins not seen moving' % (a, K, v.mean(), lo, hi, n))
    verdictB = {}
    for a in SAMP[1:]:
        for K in KS:
            dv = cov[('S6', K)] - cov[(a, K)]; lo, hi = ci(dv[idx].mean(1))
            bl.append('B,S6 - %s,%d,coverage_diff,%+.4f,%+.4f,%+.4f,%d,paired recording bootstrap 10000 default_rng(0)' % (a, K, dv.mean(), lo, hi, n))
            if K == 4:
                d = dv.mean()
                if d >= 0.05 and lo > 0:
                    lab = 'JOINT STRUCTURE MATTERS'
                elif lo <= 0 <= hi:
                    lab = 'NO EVIDENCE'
                elif hi < 0:
                    lab = 'INDEPENDENT IS BETTER'
                else:
                    lab = 'between the bars (S6 ahead by less than +.05, CI above 0)'
                verdictB[a] = (d, lo, hi, lab)
                bl.append('B,S6 - %s,4,rule_label,%s,,,%d,%s' % (a, lab, n, 'VERDICT' if a == 'INDEP-GATE' else 'reported, not the verdict'))
    for a in SAMP:
        for nm, v in (('off_support_share_of_4_futures', off4[a]), ('recs_with_any_off_support_future_K4', anyoff4[a]),
                      ('off_support_share_of_16_futures', off16[a])):
            lo, hi = ci(v[idx].mean(1))
            bl.append('B,%s,%s,%s,%.4f,%.4f,%.4f,%d,future moved-set produced by none of the 1000 particles' % (a, 4 if '4' in nm else 16, nm, v.mean(), lo, hi, n))
        bl.append('B,%s,4,covered_K4_and_truth_off_support,%d/%d,,,%d,' % (a, coveroff[a][1], coveroff[a][0], n))
    nu_l = np.array(nu_l)
    bl.append('B,-,-,nu_median_min_max,%d/%d/%d,,,%d,' % (np.median(nu_l), nu_l.min(), nu_l.max(), n))
    bl.append('B,-,-,recs_with_2^nu_below_16,%d,,,%d,' % (small, n))
    safe_write(TAB + '/k2b_joint.csv', '\n'.join(bl) + '\n')
    for a in SAMP:
        out.append('B %-11s cov K1 %.4f  K4 %.4f  K16 %.4f | off-support of 4 futures %.3f, recs with any %.3f'
                   % (a, cov[(a, 1)].mean(), cov[(a, 4)].mean(), cov[(a, 16)].mean(), off4[a].mean(), anyoff4[a].mean()))
    for a, (d, lo, hi, lab) in verdictB.items():
        out.append('B S6 - %s @4: %+.4f [%+.4f, %+.4f] -> %s' % (a, d, lo, hi, lab))
    for a in SAMP[1:]:
        for K in (1, 16):
            dv = cov[('S6', K)] - cov[(a, K)]; lo, hi = ci(dv[idx].mean(1))
            out.append('B S6 - %s @%d: %+.4f [%+.4f, %+.4f]' % (a, K, dv.mean(), lo, hi))
    print('\n'.join(out))
    safe_write(OUT + '/table_stdout.txt', '\n'.join(out) + '\n')
    print('table FINISHED %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    dict(prep=stage_prep, geo=stage_geo, table=stage_table)[sys.argv[1]]()
