"""CUBE PORT 2 belief stage (C64 (4)): the bowling gate + the SYS-M sampler (K = 4) applied to the cube teacher's ensembles.
New file; the bowling code (egb, sys_belief, sys_belief2, pr8_sampler, pr1b_coverage, sys_rulegate, v3.curve) is imported, never
edited. The apply logic is a copy of code/test_pipeline.py st_belief (rows SYS, SYS-C, NAIVE, SYSM, SYSMW, RULEGATE_A0), with the
cube look in place of the bowling seen file and the look's first frame in place of the turn view.

    python cube2_belief.py gate-bowling --points 2,8 [--frozen FILE]
        TRANSFER gate: the frozen bowling file (test_frozen/frozen.json, fitted on the 126 bowling development recordings by
        test_pipeline.py freeze) when it is given; else refitted here with the SAME code path (test_pipeline.st_freeze: egb.design /
        fit_logit per target and split on all 126, tau SYS / SYS-C / T-YOUDEN chosen on values cross-fitted within the 126).
        -> cube/port2/gate_transfer.json. Reads BOWLING development outcomes only.
    python cube2_belief.py apply --point 2 --gate transfer|xfit [--scenes ..]
        -> cube/port2/belief/<GATE>/<ROW>/p<k>/<item>_K4.npz, cube/port2/belief/<GATE>/futures_p<k>.json, state_p<k>.json
        Reads: the look (cube2_lib), the teacher npz, the gate file. No cube outcome.
    python cube2_belief.py gate-xfit --point 2          POST-ACCEPTANCE ONLY (needs cube/port2/ACCEPTED): the gate cross-fitted
        on cube folds (fit on the other 4 folds' cube rows: q from this port's ensembles, y = the cube outcome of cube/pins_p<k>.json)
        -> cube/port2/gate_xfit_p<k>.json. Reads cube outcomes: refused before acceptance.
Features of the bowling gate and how each is computed on cubes (reported, not replaced):
  q   weighted share of the teacher's members that move the cube (harness rule against the t_turn pose)        same rule
  qf  weighted share that tilt it > 45 deg                                                                      same rule
  s   survivor / mover = not seen / seen moving in the look (v3.curve.split on the look frames after t_turn)    same rule
  d   distance at the last look frame to the nearest OTHER role-1/2 body seen moving in the look (1 m if none) same rule (egb)
  f   frames left = annotated frames from the look end to t_return (bowling: time_away_registered - point)      same unit (frames,
      30 fps assumed on both data sets); cube recordings are shorter (median 16.5 frames left at +2)
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cube2_lib as C  # noqa: E402
import egb as E  # noqa: E402
from v3 import curve as CU  # noqa: E402

H = C.H
K4 = 4
GATE_T = C.P2 + '/gate_transfer.json'
ACCEPTED = C.P2 + '/ACCEPTED'


def sig(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------------------------------------------- features (copy of pin_rows)
def pin_rows(g, T, fc, k, scene, fold, left, with_outcome=False, Tret=None):
    w = np.asarray(fc['weight'], float); w = w / w.sum()
    P, Q = np.asarray(fc['position']), np.asarray(fc['quaternion'])
    vis, fall = CU.split(g, T, k)
    mv = E.seen_moving(g)
    rows, Mcols = [], []
    for c in range(len(T['role'])):
        if T['role'][c] != 2 or not T['turn_valid'][c]:
            continue
        pt, qt = T['turn_position'][c], T['turn_quaternion'][c]
        yh, _, th = H.outcome(pt[None], qt[None], P[:, c], Q[:, c])
        pk, _ = E.last_valid(g, c)
        ds = []
        for j in mv:
            if j == c:
                continue
            pj, _ = E.last_valid(g, j)
            if pk is not None and pj is not None:
                ds.append(float(np.linalg.norm(pk - pj)))
        d = max(min(ds), 1e-3) if ds else 1.0
        r = dict(scene=scene, object=int(T['object_ids'][c]), col=c, fold=fold, s='mover' if vis[c] else 'survivor',
                 q=float((w * yh).sum()), qf=float((w * (th > H.TILT_DEG)).sum()), d=d, f=int(left), vis=bool(vis[c]), fall=bool(fall[c]))
        rows.append(r); Mcols.append(yh > 0)
    M = np.column_stack(Mcols) if Mcols else np.zeros((len(w), 0), bool)
    return rows, M, w, P, Q


def turn_view(g):
    return dict(role=np.asarray(g['role']), object_ids=np.asarray(g['object_ids']), turn_position=g['position'][0],
                turn_quaternion=g['quaternion'][0], turn_valid=g['valid'][0])


# ------------------------------------------------------------------------------------------------- transfer gate (bowling)
def bowling_rows(k):
    """test_pipeline.pin_rows with outcomes on the bowling development items (egb.items_for: the 126, A0 forecasts)."""
    its = E.items_for(k)
    folds = json.load(open(E.FOLDS))['fold']
    rows, clim = [], []
    for s in sorted(its):
        it = its[s]
        g = dict(np.load(it['seen'])); T = dict(np.load(it['sealed'])); fc = np.load(it['A0'])
        w = np.asarray(fc['weight'], float); w = w / w.sum()
        P, Q = np.asarray(fc['position']), np.asarray(fc['quaternion'])
        vis, fall = CU.split(g, T, k)
        mv = E.seen_moving(g)
        for c in range(len(T['role'])):
            if T['role'][c] != 2 or not T['turn_valid'][c] or not T['return_valid'][c]:
                continue
            pt, qt = T['turn_position'][c], T['turn_quaternion'][c]
            yh, _, th = H.outcome(pt[None], qt[None], P[:, c], Q[:, c])
            pk, _ = E.last_valid(g, c)
            ds = [float(np.linalg.norm(pk - E.last_valid(g, j)[0])) for j in mv if j != c and pk is not None and E.last_valid(g, j)[0] is not None]
            d = max(min(ds), 1e-3) if ds else 1.0
            y, _, t = H.outcome(pt, qt, T['return_position'][c], T['return_quaternion'][c])
            rows.append(dict(scene=s, object=int(T['object_ids'][c]), col=c, fold=int(folds[s]), s='mover' if vis[c] else 'survivor',
                             q=float((w * yh).sum()), qf=float((w * (th > H.TILT_DEG)).sum()), d=d, f=int(it['left']),
                             vis=bool(vis[c]), fall=bool(fall[c]), y=float(y), yf=float(t > H.TILT_DEG)))
    return its, rows


def fit_gate(rows):
    """test_pipeline.st_freeze's fit: coefficients on all rows; taus on values cross-fitted within the rows."""
    import sys_belief2 as S2
    coefs = {}
    for tgt, qk, yk in (('moved', 'q', 'y'), ('fell', 'qf', 'yf')):
        for sp in ('survivor', 'mover'):
            tr = [r for r in rows if r['s'] == sp]
            if tr:
                coefs['%s|%s' % (tgt, sp)] = dict(w=E.fit_logit(E.design(tr, qk), np.array([r[yk] for r in tr], float)).tolist(),
                                                  n_train=len(tr), pos_train=int(sum(r[yk] for r in tr)))
    cv = copy.deepcopy(rows)
    E.crossfit(cv)
    gcv = np.array([r['p_star'] for r in cv]); v = np.array([r['vis'] for r in rows]); y = np.array([r['y'] for r in rows])
    q = np.array([r['q'] for r in rows])
    vals = [(t,) + S2.rates(v | (gcv >= t), y) for t in S2.TAUS]
    ts, tc = S2.choose(vals)
    ty = S2.choose([(t,) + S2.rates(v | (q >= t), y) for t in S2.TAUS])[0]
    return dict(n_pins=len(rows), coefs=coefs, tau={'SYS': ts, 'SYS-C': tc, 'T-YOUDEN': ty}, tau_curve=[list(x) for x in vals],
                fit_rows_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


def cmd_gate_bowling(a):
    out = dict(what='TRANSFER gate for cubes (C64 (4)): bowling gate on the 126 bowling development recordings', time=time.strftime('%F %T'),
               points={})
    if a.frozen:
        F = json.load(open(a.frozen))
        assert len(F['fit_recordings']) == 126
        out['source'] = 'frozen file %s (test_pipeline.py freeze); points absent from it are refitted with the same code path' % a.frozen
        for k in [int(x) for x in a.points.split(',')]:
            its, rows = bowling_rows(k)
            assert len(its) == 126, len(its)
            ref = fit_gate(rows)
            if str(k) in F['points']:
                f = F['points'][str(k)]
                md = max(float(np.abs(np.array(f['coefs'][c]['w']) - np.array(ref['coefs'][c]['w'])).max()) for c in ref['coefs'])
                out['points'][str(k)] = {key: f[key] for key in ('n_pins', 'coefs', 'tau')}
                out['points'][str(k)].update(source='frozen', refit_max_abs_coef_diff=md, refit_tau_equal=(ref['tau'] == f['tau']),
                                             refit_rows_sha_equal=(ref['fit_rows_sha256'] == f.get('fit_rows_sha256')))
            else:
                out['points'][str(k)] = dict(ref, source='REFIT (point not in the frozen file)')
            print('bowling gate +%d: %s, tau %s' % (k, out['points'][str(k)]['source'], out['points'][str(k)]['tau']),
                  out['points'][str(k)].get('refit_max_abs_coef_diff', ''), flush=True)
    else:
        out['source'] = 'refitted with test_pipeline.st_freeze code path (copied in cube2_belief.fit_gate) on egb.items_for (126)'
        for k in [int(x) for x in a.points.split(',')]:
            its, rows = bowling_rows(k)
            assert len(its) == 126, len(its)
            out['points'][str(k)] = fit_gate(rows)
            print('bowling gate +%d: %d pins, tau %s' % (k, len(rows), out['points'][str(k)]['tau']), flush=True)
    C.jdump(out, a.gate_out or GATE_T)


# ------------------------------------------------------------------------------------------------- apply (copy of st_belief)
def item_name(scene, point):
    return scene.replace('/', '__') + '__L%d' % (1 + point)


def cmd_apply(a):
    import sys_belief as SB
    import pr8_sampler as P8
    import pr1b_coverage as P1B
    import sys_rulegate as RG
    k = a.point
    if a.gate == 'transfer':
        Fk = json.load(open(a.gate_file or GATE_T))['points'][str(k)]
        gate_of = lambda s: Fk
    else:
        assert os.path.exists(ACCEPTED), 'xfit gate needs cube outcomes: only after acceptance (cube/port2/ACCEPTED)'
        X = json.load(open(C.P2 + '/gate_xfit_p%d.json' % k))
        fo = C.folds()
        gate_of = lambda s: X['folds'][str(fo[s])]
    tdir = a.teacher or '%s/teacher/p%d' % (C.P2, k)
    odir = a.odir or '%s/belief/%s' % (C.P2, a.gate.upper())
    scenes = a.scenes.split(',') if a.scenes else C.recordings(k)
    state, futs, missing = {}, {}, []
    for s in scenes:
        item = item_name(s, k)
        f = os.path.join(tdir, item + '.npz')
        if not os.path.exists(f):
            missing.append(s); continue
        g = C.look(s, k); T = turn_view(g); fc = np.load(f)
        Fk = gate_of(s); tau = Fk['tau']; cf = Fk['coefs']
        rows, M, w, P, Q = pin_rows(g, T, fc, k, s, -1, g['frames_left'])
        gm = np.array([float(sig(E.design([r], 'q')[0] @ np.array(cf['moved|' + r['s']]['w']))) for r in rows])
        gf = np.array([float(sig(E.design([r], 'qf')[0] @ np.array(cf['fell|' + r['s']]['w']))) for r in rows])
        vis = np.array([r['vis'] for r in rows]); und = ~vis
        objs = np.array([r['object'] for r in rows])
        outs = {}
        for name in ('SYS', 'SYS-C'):
            dvec = (vis | (gm >= tau[name])).astype(int)
            mis = (M != dvec[None].astype(bool)).sum(1)
            mn = int(mis.min()); at = np.where(mis == mn)[0]
            zw = bool(w[at].sum() <= 0)
            ix = at[SB.sys4(np.ones(len(at)) if zw else w[at], SB.SEED, item)]
            outs[name] = dict(position=P[ix], quaternion=Q[ix], member_index=ix, min_mismatch=mn, n_at_min=len(at), d=dvec, g=gm,
                              tau=tau[name], objects=objs, weight=np.full(K4, 1.0 / K4), zero_weight_at_min=zw)
        i0 = SB.sys4(w / w.sum(), SB.SEED, item)
        outs['NAIVE'] = dict(position=P[i0], quaternion=Q[i0], member_index=i0, weight=np.full(K4, 1.0 / K4))
        G = P8.groups(M, w)
        og, noval = P8.order_g(G, M, w, gm, und, vis, 1)
        f1 = int(outs['SYS']['member_index'][0]); kb1 = M[f1].tobytes()
        gid = {M[m[0]].tobytes(): i for i, m in enumerate(G)}
        g1 = G[gid[kb1]]
        G6 = [np.r_[f1, g1[g1 != f1]]] + [G[gi] for gi in og if M[G[gi][0]].tobytes() != kb1]
        im, fill = P8.take(G6, range(len(G6)), K4)
        outs['SYSM'] = dict(position=P[im], quaternion=Q[im], member_index=im, moved=M[im].astype(np.int64), d=outs['SYS']['d'],
                            g=gm, objects=objs, weight=np.full(K4, 1.0 / K4), fill=bool(fill), no_valid_group=bool(noval))
        G6W = [G6[0]] + [G[gi] for gi in P8.order_w(G, w) if M[G[gi][0]].tobytes() != kb1]
        iw, fillw = P8.take(G6W, range(len(G6W)), K4)
        outs['SYSMW'] = dict(position=P[iw], quaternion=Q[iw], member_index=iw, moved=M[iw].astype(np.int64), objects=objs,
                             weight=np.full(K4, 1.0 / K4), fill=bool(fillw))
        mstar = int(np.argmax(w)); dr = []
        for r in rows:
            if r['vis']:
                dr.append(1); continue
            pl, ql = E.last_valid(g, r['col'])
            if pl is None:
                dr.append(0); continue
            dp_ = float(np.linalg.norm(P[mstar, r['col']] - pl)); da = float(RG.qangle(Q[mstar, r['col']], ql))
            dr.append(int(dp_ >= RG.MOVE_M or da >= RG.MOVE_DEG))
        dr = np.array(dr)
        misr = (M != dr[None].astype(bool)).sum(1); mnr = int(misr.min()); atr = np.where(misr == mnr)[0]
        ir = atr[SB.sys4(w[atr], SB.SEED, item)]
        outs['RULEGATE_A0'] = dict(position=P[ir], quaternion=Q[ir], member_index=ir, min_mismatch=mnr, n_at_min=len(atr), d=dr,
                                   mstar=mstar, objects=objs, weight=np.full(K4, 1.0 / K4))
        mis_d = (M != outs['SYS']['d'][None].astype(bool)).sum(1)
        fut = {}
        for Kc in (1, 2, 3, 4):
            fut['SYS-M|%d' % Kc] = P8.take(G6, range(len(G6)), Kc)[0]
            fut['SYSMW|%d' % Kc] = P8.take(G6W, range(len(G6W)), Kc)[0]
            fut['NAIVE|%d' % Kc] = P1B.draw_b(w, item, Kc)
            fut['SYS|%d' % Kc] = outs['SYS']['member_index'] if Kc == 4 else P1B.draw_a(mis_d, w, item, Kc)
            fut['RULEGATE_A0|%d' % Kc] = ir[:Kc]
        futs[s] = dict(item=item, objects=[int(o) for o in objs], seen_moving=[int(o) for o in objs[vis]],
                       futures={key: M[np.asarray(v)].astype(int).tolist() for key, v in fut.items()},
                       members={key: [int(x) for x in v] for key, v in fut.items()}, ensemble_distinct=int(len(np.unique(M, axis=0))))
        for name, z in outs.items():
            o = '%s/%s/p%d/%s_K4.npz' % (odir, name, k, item)
            os.makedirs(os.path.dirname(o), exist_ok=True)
            np.savez(o[:-4] + '.tmp.npz', **z); os.replace(o[:-4] + '.tmp.npz', o)
        for j, r in enumerate(rows):
            state['%s|%d' % (s, r['object'])] = {'A0': [r['q'], r['qf']], 'SYS-d': float(outs['SYS']['d'][j]),
                                                 'SYS-C-d': float(outs['SYS-C']['d'][j]), 'g': [float(gm[j]), float(gf[j])],
                                                 'split': 'visible' if r['vis'] else 'undecided', 'features': {x: r[x] for x in ('q', 'qf', 'd', 'f', 's')}}
    tag = '' if not a.scenes else '_subset'
    C.jdump(dict(point=k, gate=a.gate, pins=state, missing_teacher=missing), '%s/state_p%d%s.json' % (odir, k, tag))
    C.jdump(dict(point=k, gate=a.gate, recordings=futs), '%s/futures_p%d%s.json' % (odir, k, tag))
    print('belief %s +%d: %d recordings, %d cubes, %d without a teacher file' % (a.gate, k, len(futs), len(state), len(missing)), flush=True)


# ------------------------------------------------------------------------------------------------- xfit gate (after acceptance)
def cmd_gate_xfit(a):
    assert os.path.exists(ACCEPTED), 'reads cube outcomes: only after the commander accepts (cube/port2/ACCEPTED)'
    k = a.point
    tdir = a.teacher or '%s/teacher/p%d' % (C.P2, k)
    pins = {(r['scene'], int(r['object'])): r for r in json.load(open(C.CU + '/pins_p%d.json' % k))}
    fo = C.folds()
    rows = []
    for s in C.recordings(k):
        f = os.path.join(tdir, item_name(s, k) + '.npz')
        if not os.path.exists(f):
            continue
        g = C.look(s, k)
        rs, _, _, _, _ = pin_rows(g, turn_view(g), np.load(f), k, s, fo[s], g['frames_left'])
        for r in rs:
            p = pins.get((s, r['object']))
            if p is None:                     # not scored (no valid return pose)
                continue
            r['y'], r['yf'] = float(p['outcome']), float(p['fell'])
            rows.append(r)
    out = dict(point=k, what='CUBE-METHOD-XFIT gate: fitted per cube fold on the other 4 folds (C64 (4))', folds={})
    for f_ in sorted(set(fo.values())):
        tr = [r for r in rows if r['fold'] != f_]
        out['folds'][str(f_)] = fit_gate(tr)
    C.jdump(out, C.P2 + '/gate_xfit_p%d.json' % k)
    print('xfit gate +%d: %d cube rows' % (k, len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['gate-bowling', 'apply', 'gate-xfit'])
    ap.add_argument('--points', default='2,8'); ap.add_argument('--point', type=int, default=2)
    ap.add_argument('--gate', default='transfer', choices=['transfer', 'xfit']); ap.add_argument('--frozen', default='')
    ap.add_argument('--scenes', default=''); ap.add_argument('--teacher', default=''); ap.add_argument('--odir', default='')
    ap.add_argument('--gate-out', default=''); ap.add_argument('--gate-file', default='')
    a = ap.parse_args()
    dict({'gate-bowling': cmd_gate_bowling, 'apply': cmd_apply, 'gate-xfit': cmd_gate_xfit})[a.cmd](a)


if __name__ == '__main__':
    main()
