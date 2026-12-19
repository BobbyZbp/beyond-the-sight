"""CARD K2 (DIRECTIONS_1218.md; decision.md C73): how much does the true starting state fix the outcome? Resolution only, two arms.
EXPLORATORY, development only, CPU, one process. Readings fixed before computing: probes/k2/BARS_k2.md. All numbers UNVERIFIED.
    python k2_resolution.py --point 0|2     -> probes/k2/p{k}.pkl   (features, predictions, checks)
    python k2_resolution.py --table         -> tables/k2_resolution.csv
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import argparse, json, pickle, sys, time, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import pr2_run as P2                 # noqa: E402  (gt_state, FC)

OO = E.OO
OUT = OO + '/probes/k2'
FPS = 30.0
ARMS = ['GEO-TRUE', 'GEO-EST', 'GEO-TRUE+q', 'GEO-EST+q', 'SHARE', 'GATE']
MODELS = ['logit', 'trees']
GEO_NAMES = ['along', 'perp', 'speed', 'head_cos', 'head_sin', 'n_ahead', 'nn_dist', 'dist_first', 'rank']


def dev_ids():
    ids = []
    for f in range(5):
        ids += [l.strip() for l in open(OO + '/devfix/recordings_fold%d.txt' % f) if l.strip()]
    assert len(ids) == len(set(ids)) == 126
    rr = set(json.load(open(OO + '/T3/readout_real.json'))['frames'])
    assert set(ids) <= rr and len(rr) == 126, 'ids not in readout_real'
    return sorted(ids)


# ------------------------------------------------------------------------------------------------- feature function (one, fed twice)
def feats(ball_xy, vel_xy, pins_xy, r_ball, r_pin):
    """pins_xy: dict k -> xy. returns dict k -> feature vector (GEO_NAMES order)"""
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


def rec_features(s, it):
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
    # ---- GEO-TRUE (oracle): gt_state, may assert -> recording dropped by the caller
    gt = P2.gt_state(s, g, scene)
    true_pins = {bodies[j]['column']: np.asarray(v[0])[:2] for j, v in gt['pins'].items()}
    ftrue = feats(np.asarray(gt['ball_pos'])[:2], np.asarray(gt['ball_vel'])[:2], true_pins, r_ball, r_pin)
    info.update(gt_ball_frames=list(gt['ball_frames']), t_turn_frame=gt['t_turn_frame'],
                post_turn_frames=int(sum(f > gt['t_turn_frame'] for f in gt['ball_frames'])))
    # ---- GEO-EST: pr5_gate.g2_features lines (coef / v / bl), then the scene frame (BARS R5)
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
    common = set(true_pins) & set(est_pins)
    info['max_pin_xy_true_minus_est'] = max(float(np.linalg.norm(true_pins[k] - est_pins[k])) for k in common) if common else np.nan
    info['pin_sets_equal'] = set(true_pins) == set(est_pins)
    info['ball_pos_true_minus_est'] = float(np.linalg.norm(np.asarray(gt['ball_pos'])[:2] - bl_s[:2]))
    info['heading_true_minus_est_deg'] = float(np.degrees(np.angle(np.exp(1j * (np.arctan2(gt['ball_vel'][1], gt['ball_vel'][0])
                                                                                - np.arctan2(v_s[1], v_s[0]))))))
    info['speed_true'] = float(np.linalg.norm(gt['ball_vel'][:2])); info['speed_est'] = float(np.linalg.norm(v_s[:2]))
    return ftrue, fest, info


def fill(fd, k):
    if k in fd:
        return fd[k], 0
    sp = next(iter(fd.values()))[2:5] if fd else [0.0, 1.0, 0.0]
    x = list(NEUTRAL); x[2:5] = sp
    return x, 1


# ------------------------------------------------------------------------------------------------- models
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


# ------------------------------------------------------------------------------------------------- run
def run_point(point):
    t0 = time.time()
    ids = dev_ids()
    Fj = json.load(open(OO + '/sys/features_A0FIX_p%d.json' % point))
    rows = Fj['rows']
    assert {r['scene'] for r in rows} == set(ids), 'features scenes != fold ids'
    # SHARE check: p_platt == Platt(logit q) with stored coefs (BARS R3)
    mx = 0.0
    for r in rows:
        w = Fj['coefs']['platt|moved|fold%d' % r['fold']]['w']
        q = r['q']
        qq = np.clip(q, 1e-3, 1 - 1e-3)   # egb.design clip
        mx = max(mx, abs(1 / (1 + np.exp(-(w[0] + w[1] * np.log(qq / (1 - qq))))) - r['p_platt']))
    its = E.items_for(point)
    assert set(ids) <= set(its)
    geo, drops, infos = {}, {}, []
    for s in ids:
        try:
            ft, fe, inf = rec_features(s, its[s])
        except AssertionError as ex:
            drops[s] = repr(ex); continue
        geo[s] = (ft, fe); infos.append(inf)
    sel = [r for r in rows if r['s'] == 'survivor' and r['scene'] in geo]
    n_drop_rows = sum(1 for r in rows if r['s'] == 'survivor' and r['scene'] not in geo)
    Xt, Xe, nmiss_t, nmiss_e = [], [], 0, 0
    for r in sel:
        ft, fe = geo[r['scene']]
        a, m1 = fill(ft, r['col']); b, m2 = fill(fe, r['col'])
        Xt.append(a); Xe.append(b); nmiss_t += m1; nmiss_e += m2
    Xt, Xe = np.array(Xt, float), np.array(Xe, float)
    q = np.clip(np.array([r['q'] for r in sel]), 1e-3, 1 - 1e-3); lq = np.log(q / (1 - q))[:, None]
    y = np.array([r['y'] for r in sel], float)
    fold = np.array([r['fold'] for r in sel]); scene = np.array([r['scene'] for r in sel])
    Xs = {'GEO-TRUE': Xt, 'GEO-EST': Xe, 'GEO-TRUE+q': np.hstack([Xt, lq]), 'GEO-EST+q': np.hstack([Xe, lq])}
    res = dict(point=point, keys=[(r['scene'], r['object']) for r in sel], y=y, fold=fold, scene=scene, drops=drops,
               n_drop_rows=n_drop_rows, nmiss_true=nmiss_t, nmiss_est=nmiss_e, infos=infos, platt_check=mx, pred={}, choice={}, leak={},
               SHARE=np.array([r['p_platt'] for r in sel]), GATE=np.array([r['p_star'] for r in sel]))
    pin_diag = np.nanmax([i['max_pin_xy_true_minus_est'] for i in infos])
    print('p%d recs %d dropped %d pins %d pos %d | geo-missing true %d est %d | p_platt check %.2e | max pin xy TRUE-EST %.4g m (%.0fs)'
          % (point, len(geo), len(drops), len(y), int(y.sum()), nmiss_t, nmiss_e, mx, pin_diag, time.time() - t0), flush=True)
    print('dropped:', drops, flush=True)
    yp = y.copy(); f0 = np.where(fold == 0)[0]
    yp[f0] = y[f0][np.random.default_rng(0).permutation(len(f0))]
    for arm, X in Xs.items():
        for mn, cls in (('logit', Logit), ('trees', Trees)):
            t1 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                g, ch = crossfit(cls, X, y, fold)
                gp, _ = crossfit(cls, X, yp, fold)
            res['pred'][(arm, mn)] = g; res['choice'][(arm, mn)] = ch
            res['leak'][(arm, mn)] = dict(max_abs_change_fold0=float(np.abs(gp[f0] - g[f0]).max()),
                                          n_labels_changed=int((yp[f0] != y[f0]).sum()),
                                          max_abs_change_other=float(np.abs(gp[fold != 0] - g[fold != 0]).max()))
            print('p%d %s %s choice %s leak %s (%.0fs)' % (point, arm, mn, ch, res['leak'][(arm, mn)], time.time() - t1), flush=True)
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(res, open(OUT + '/p%d.pkl' % point, 'wb'))
    print('p%d FINISHED %.0fs' % (point, time.time() - t0), flush=True)


# ------------------------------------------------------------------------------------------------- table
BINS = np.linspace(0, 1, 11)


def boot_setup(scene):
    recs = sorted(set(scene)); ri = {s: i for i, s in enumerate(recs)}
    ra = np.array([ri[s] for s in scene])
    idx = np.random.default_rng(0).integers(0, len(recs), size=(10000, len(recs)))
    Cn = np.stack([np.bincount(r, minlength=len(recs)) for r in idx]).astype(float)
    return recs, ra, Cn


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
    return np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


def run_table():
    lines = ['point,arm,model,metric,value,lo,hi,n_pins,n_pos,n_recs']
    verdict = {}
    for k in (0, 2):
        R = pickle.load(open(OUT + '/p%d.pkl' % k, 'rb'))
        y = R['y']; recs, ra, Cn = boot_setup(R['scene']); nrec = len(recs)
        npins, npos = len(y), int(y.sum())
        add = lambda arm, mn, met, v, lo, hi: lines.append('%d,%s,%s,%s,%.4f,%.4f,%.4f,%d,%d,%d' % (k, arm, mn, met, v, lo, hi, npins, npos, nrec))
        A, Rs = {}, {}
        vals = {('SHARE', '-'): R['SHARE'], ('GATE', '-'): R['GATE']}
        vals.update(R['pred'])
        for (arm, mn), g in vals.items():
            A[(arm, mn)] = auc_boot(g, y, ra, nrec, Cn); Rs[(arm, mn)] = res_boot(g, y, ra, nrec, Cn)
            add(arm, mn, 'AUC', A[(arm, mn)][0], *ci(A[(arm, mn)][1]))
            add(arm, mn, 'brier_resolution', Rs[(arm, mn)][0], *ci(Rs[(arm, mn)][1]))
        for mn in MODELS:
            for arm in ('GEO-TRUE', 'GEO-EST', 'GEO-TRUE+q', 'GEO-EST+q'):
                for base in ('SHARE', 'GATE'):
                    d = A[(arm, mn)][0] - A[(base, '-')][0]; lo, hi = ci(A[(arm, mn)][1] - A[(base, '-')][1])
                    add(arm + ' - ' + base, mn, 'dAUC', d, lo, hi)
                    verdict[(k, mn, arm, base)] = (d, lo, hi)
            d = A[('GEO-TRUE+q', mn)][0] - A[('GEO-EST+q', mn)][0]; lo, hi = ci(A[('GEO-TRUE+q', mn)][1] - A[('GEO-EST+q', mn)][1])
            add('GEO-TRUE+q - GEO-EST+q', mn, 'dAUC', d, lo, hi)
        d = A[('GATE', '-')][0] - A[('SHARE', '-')][0]; lo, hi = ci(A[('GATE', '-')][1] - A[('SHARE', '-')][1])
        add('GATE - SHARE', '-', 'dAUC', d, lo, hi)
        for (arm, mn), L in R['leak'].items():
            lines.append('%d,%s,%s,leak_max_abs_change_fold0,%.3g,,,,,' % (k, arm, mn, L['max_abs_change_fold0']))
        for (arm, mn), ch in R['choice'].items():
            if mn == 'trees':
                lines.append('%d,%s,%s,depth_per_fold,%s,,,,,' % (k, arm, mn, '/'.join(str(ch[j]) for j in range(5))))
        lines.append('%d,-,-,recordings_dropped_by_gt_state,%d,,,,,' % (k, len(R['drops'])))
        lines.append('%d,-,-,recs_with_post_turn_ball_frame,%d,,,,,' % (k, sum(i['post_turn_frames'] > 0 for i in R['infos'])))
        lines.append('%d,-,-,pins_geo_missing_true_est,%d/%d,,,,,' % (k, R['nmiss_true'], R['nmiss_est']))
        lines.append('%d,-,-,p_platt_recompute_maxdiff,%.3g,,,,,' % (k, R['platt_check']))
        hd = np.array([abs(i['heading_true_minus_est_deg']) for i in R['infos']])
        lines.append('%d,-,-,median_abs_heading_true_minus_est_deg,%.3f,,,,,' % (k, float(np.median(hd))))
        bp = np.array([i['ball_pos_true_minus_est'] for i in R['infos']])
        lines.append('%d,-,-,median_ball_pos_true_minus_est_m,%.4f,,,,,' % (k, float(np.median(bp))))
        lines.append('%d,-,-,max_pin_xy_true_minus_est_m,%.3g,,,,,' % (k, float(np.nanmax([i['max_pin_xy_true_minus_est'] for i in R['infos']]))))
    open(OO + '/tables/k2_resolution.csv', 'w').write('\n'.join(lines) + '\n')
    for k in (0, 2):
        for mn in MODELS:
            t = verdict[(k, mn, 'GEO-TRUE+q', 'SHARE')]; e = verdict[(k, mn, 'GEO-EST+q', 'SHARE')]; r = verdict[(k, mn, 'GEO-EST+q', 'GATE')]
            lim = t[0] < 0.03 or (t[1] <= 0 <= t[2])
            gap = t[0] >= 0.03 and t[1] > 0 and (e[1] <= 0 <= e[2])
            usa = r[0] >= 0.03 and r[1] > 0
            out = [n for n, f in (('INFORMATION LIMIT', lim), ('BALL-LINE GAP', gap), ('USABLE RESIDUAL', usa)) if f] or ['INCONCLUSIVE']
            print('p%d %s: TRUE+q-SHARE %.4f [%.4f, %.4f]; EST+q-SHARE %.4f [%.4f, %.4f]; EST+q-GATE %.4f [%.4f, %.4f] -> %s'
                  % ((k, mn) + t + e + r + (' + '.join(out),)))
    print('wrote tables/k2_resolution.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--point', type=int, choices=[0, 2]); ap.add_argument('--table', action='store_true')
    a = ap.parse_args()
    run_table() if a.table else run_point(a.point)


if __name__ == '__main__':
    main()
