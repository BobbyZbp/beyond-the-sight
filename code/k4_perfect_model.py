"""CARD K4 (decision.md C76): the perfect-model check. EXPLORATORY, development recordings only, CPU, one process, stored particles.
Readings fixed before computing: probes/k4/BARS_k4.md. Every number UNVERIFIED until a fresh verifier recomputes it.
Inputs loaded as night_e1_e2 / k2b_resolution do (sys_belief_m.run_point + night_e1_e2.build_g6, teacher A0, devfix/oo).
    PYTHONPATH= BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8 $B/env/rfr/bin/python code/k4_perfect_model.py
Writes (refuses to overwrite) tables/k4_perfect_model.csv, tables/k4_reliability.csv, probes/k4/stdout.txt
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import json, sys, time
import numpy as np

B = '/pscratch/sd/b/bobby/rfr_b'
OO = B + '/oov2'
DATA = OO + '/devfix/oo'
TAB = os.environ.get('K4_TAB', OO + '/tables')          # override only for a verifier's rerun into a fresh folder
PRB = os.environ.get('K4_PRB', OO + '/probes/k4')
sys.path.insert(0, OO + '/code')
import egb as E                      # noqa: E402
assert E.DEV_RUNS == B + '/deps/stage0_v3/ROLEFIX_T8', 'set BTS_DEV_RUNS=$B/deps/stage0_v3/ROLEFIX_T8'
import night_e1_e2 as N              # noqa: E402  (sets SM.OO = devfix/oo on import)
import sys_belief_m as SM            # noqa: E402
import pr8_sampler as P8             # noqa: E402
assert SM.OO == DATA

ND = 200
KS = (1, 4, 16)
OBS_C76 = dict(auc=.804, cov={1: .127, 4: .365, 16: .675})
GOLD_COV4 = {0: .3651, 2: .5635}
OUTL = []


def say(s):
    print(s, flush=True); OUTL.append(s)


def dev_ids():
    ids = []
    for f in range(5):
        ids += [l.strip() for l in open(OO + '/devfix/recordings_fold%d.txt' % f) if l.strip()]
    assert len(ids) == len(set(ids)) == 126
    return sorted(ids)


def auc(g, y):
    """pooled Mann-Whitney AUC, ties 1/2"""
    y = np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.nan
    from scipy.stats import rankdata
    r = rankdata(g)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def platt(share, folds, coefs):
    qq = np.clip(share, 1e-3, 1 - 1e-3)
    lq = np.log(qq / (1 - qq))
    w0 = np.array([coefs['platt|moved|fold%d' % f]['w'][0] for f in folds])
    w1 = np.array([coefs['platt|moved|fold%d' % f]['w'][1] for f in folds])
    return 1 / (1 + np.exp(-(w0 + w1 * lq)))


def word(d, near, far):
    if abs(d) <= near:
        return 'CONSISTENT'
    if d >= far:
        return 'OVERCONFIDENT'
    if -d >= far:
        return 'UNDERCONFIDENT'
    return 'UNCLEAR'


def summ(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def pos_of(obs, v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float(((v < obs).sum() + 0.5 * (v == obs).sum()) / len(v))


def load(k, ids):
    t0 = time.time()
    R = SM.run_point(k)
    recs = sorted(R)
    assert recs == ids, 'run_point recordings != fold ids'
    G6s = N.build_g6(k)
    F = json.load(open(DATA + '/sys/belief3/features_A0_p%d.json' % k))
    rmap = {(r['scene'], int(r['object'])): r for r in F['rows']}
    recd = {}
    for s in recs:
        r = R[s]; G6 = G6s[s][0]
        assert np.array_equal(P8.take(G6, range(len(G6)), 4)[0], r['D'][('SYS-M', 4)]), s
        pins = r['sel'] & r['und']
        Ms = r['M'][:, pins]; w = np.asarray(r['w'], float)
        assert abs(w.sum() - 1) < 1e-9 and len(w) == Ms.shape[0]
        objs = np.array(r['objs'])[pins]
        rows = [rmap[(s, int(o))] for o in objs]
        assert all(int(x['y']) == int(yy) for x, yy in zip(rows, r['y'][pins]))
        futs = {K: Ms[P8.take(G6, range(len(G6)), K)[0]] for K in KS}
        vis_s = r['sel'] & r['vis']
        consist = r['M'][:, vis_s].all(1) if vis_s.any() else np.ones(len(w), bool)
        recd[s] = dict(M=Ms, w=w, y=r['y'][pins].astype(bool), q=np.array([x['q'] for x in rows]),
                       pp=np.array([x['p_platt'] for x in rows]), fold=np.array([int(x['fold']) for x in rows]),
                       futs=futs, consist=consist, n_vis=int(vis_s.sum()))
    del R, G6s
    say('loaded +%d in %.0fs' % (k, time.time() - t0))
    return recd, F['coefs']


def run_look(k, recd, coefs, rowsT, rowsR):
    recs = sorted(recd); n = len(recs)
    y = np.concatenate([recd[s]['y'] for s in recs])
    s_full = np.concatenate([recd[s]['M'].T.astype(float) @ recd[s]['w'] for s in recs])
    q = np.concatenate([recd[s]['q'] for s in recs]); pp = np.concatenate([recd[s]['pp'] for s in recs])
    fold = np.concatenate([recd[s]['fold'] for s in recs])
    cov = {K: np.array([float((recd[s]['futs'][K] == recd[s]['y'][None]).all(1).any()) for s in recs]) for K in KS}
    a_pp, a_q, a_s = auc(pp, y), auc(q, y), auc(s_full, y)
    a_qplatt = auc(platt(q, fold, coefs), y)
    say('GOLDEN +%d: recordings %d, pins %d, moved %d; AUC stored p_platt %.4f, raw q %.4f, raw share from particles %.4f, '
        'Platt(q) from coefs %.4f; max|share - q| %.2e; coverage K1/4/16 %.4f / %.4f / %.4f'
        % (k, n, len(y), int(y.sum()), a_pp, a_q, a_s, a_qplatt, np.abs(s_full - q).max(), cov[1].mean(), cov[4].mean(), cov[16].mean()))
    if n != 126 or abs(cov[4].mean() - GOLD_COV4[k]) >= 5e-5:
        sys.exit('GOLDEN FAILED at +%d' % k)
    if k == 0:
        bad = (len(y) != 1007 or int(y.sum()) != 399 or abs(a_pp - OBS_C76['auc']) > .002
               or any(round(cov[K].mean(), 3) != OBS_C76['cov'][K] for K in KS))
        if bad:
            sys.exit('GOLDEN FAILED at +0 (pins / AUC / coverage)')
    obs = dict(auc_raw=a_s, auc_platt=a_pp, cov={K: cov[K].mean() for K in KS})

    def draws(mode):
        rng = np.random.default_rng(0)
        A_raw, A_pl, C = np.zeros(ND), np.zeros(ND), {K: np.zeros(ND) for K in KS}
        n_degen = 0; n_nocons = 0
        for d in range(ND):
            sh, yt = [], []
            hit = {K: 0 for K in KS}
            for s in recs:
                r = recd[s]; w = r['w']; M = r['M']; Nn = len(w)
                if mode == 'weight':
                    j = int(rng.choice(Nn, p=w))
                elif mode == 'uniform':
                    j = int(rng.integers(Nn))
                else:                         # 'consistent' (R8): by weight among particles moving every seen-moving pin
                    wc = w * r['consist']
                    if wc.sum() <= 0:
                        wc = w; n_nocons += 1
                    j = int(rng.choice(Nn, p=wc / wc.sum()))
                tj = M[j]
                full = M.T.astype(float) @ w
                if 1 - w[j] < 1e-12:
                    loo = full; n_degen += 1
                else:
                    loo = (full - w[j] * tj) / (1 - w[j])
                sh.append(loo); yt.append(tj)
                for K in KS:
                    hit[K] += int((r['futs'][K] == tj[None]).all(1).any())
            sh = np.concatenate(sh); yt = np.concatenate(yt)
            A_raw[d] = auc(sh, yt); A_pl[d] = auc(platt(sh, fold, coefs), yt)
            for K in KS:
                C[K][d] = hit[K] / n
        return A_raw, A_pl, C, n_degen, n_nocons

    modes = ('weight', 'uniform') + (('consistent',) if k == 2 else ())
    look = '+%d' % k
    for mode in modes:
        t0 = time.time()
        A_raw, A_pl, C, nd, nc = draws(mode)
        role = {'weight': 'primary' if k == 0 else 'reported', 'uniform': 'context', 'consistent': 'context (R8)'}[mode]
        say('%s %-10s (%s) %.0fs; degenerate LOO %d; recs with no consistent particle (draw-recs) %d; nan AUC draws %d'
            % (look, mode, role, time.time() - t0, nd, nc, int(np.isnan(A_raw).sum())))
        for nm, v, o, o76 in (('AUC raw share (primary form)', A_raw, obs['auc_raw'], OBS_C76['auc']),
                              ('AUC Platt form (secondary)', A_pl, obs['auc_platt'], OBS_C76['auc'])):
            m, lo, hi = summ(v)
            wd = word(m - o, .03, .06) if mode == 'weight' else ''
            w76 = word(m - o76, .03, .06) if (mode == 'weight' and k == 0) else ''
            rowsT.append(dict(look=look, draw_mode=mode, role=role, quantity=nm, K='', pm_mean='%.4f' % m, pm_lo='%.4f' % lo, pm_hi='%.4f' % hi,
                              observed='%.4f' % o, pm_minus_observed='%+.4f' % (m - o), observed_inside_range=int(lo <= o <= hi),
                              share_draws_le_observed='%.3f' % pos_of(o, v), verdict_vs_same_form=wd, verdict_vs_804=w76, n_draws=ND))
            say('  %s: A_pm %.4f [%.4f, %.4f]  observed %.4f  diff %+.4f  inside %d  share<=obs %.3f  %s %s'
                % (nm, m, lo, hi, o, m - o, int(lo <= o <= hi), pos_of(o, v), wd, ('| vs .804: ' + w76) if w76 else ''))
        for K in KS:
            m, lo, hi = summ(C[K]); o = obs['cov'][K]
            wd = word(m - o, .05, .10) if (mode == 'weight' and K == 4) else ''
            rowsT.append(dict(look=look, draw_mode=mode, role=role, quantity='coverage of method sampler', K=K, pm_mean='%.4f' % m,
                              pm_lo='%.4f' % lo, pm_hi='%.4f' % hi, observed='%.4f' % o, pm_minus_observed='%+.4f' % (m - o),
                              observed_inside_range=int(lo <= o <= hi), share_draws_le_observed='%.3f' % pos_of(o, C[K]),
                              verdict_vs_same_form=wd, verdict_vs_804='', n_draws=ND))
            say('  coverage K=%2d: C_pm %.4f [%.4f, %.4f]  observed %.4f  diff %+.4f  inside %d  share<=obs %.3f  %s'
                % (K, m, lo, hi, o, m - o, int(lo <= o <= hi), pos_of(o, C[K]), wd))
    # reliability (R9): full share vs real outcomes
    b = np.clip(np.floor(s_full * 10).astype(int), 0, 9)
    for i in range(10):
        m = b == i
        rowsR.append(dict(look=look, bin='%d (%.1f-%.1f)' % (i + 1, i / 10, (i + 1) / 10), n_pins=int(m.sum()),
                          mean_share='%.4f' % s_full[m].mean() if m.any() else '', observed_moved_rate='%.4f' % y[m].mean() if m.any() else '',
                          n_moved=int(y[m].sum())))
        say('  rel %s bin %2d n %4d mean share %s moved rate %s' % (look, i + 1, m.sum(), rowsR[-1]['mean_share'], rowsR[-1]['observed_moved_rate']))
    say('  %s overall: mean share %.4f, moved rate %.4f' % (look, s_full.mean(), y.mean()))


def wcsv(path, rows):
    import csv
    assert not os.path.exists(path), 'refuse to overwrite ' + path
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    say('wrote %s (%d rows)' % (path, len(rows)))


def main():
    t0 = time.time()
    for p in (TAB + '/k4_perfect_model.csv', TAB + '/k4_reliability.csv', PRB + '/stdout.txt'):
        assert not os.path.exists(p), 'refuse to overwrite ' + p
    ids = dev_ids()
    rowsT, rowsR = [], []
    for k in (0, 2):
        recd, coefs = load(k, ids)
        run_look(k, recd, coefs, rowsT, rowsR)
        del recd
    wcsv(TAB + '/k4_perfect_model.csv', rowsT)
    wcsv(TAB + '/k4_reliability.csv', rowsR)
    say('FINISHED %.0fs' % (time.time() - t0))
    with open(PRB + '/stdout.txt', 'w') as fh:
        fh.write('\n'.join(OUTL) + '\n')


if __name__ == '__main__':
    main()
