"""PR8b: 2 x 2 ablation {weights only, learned-score (gate) weighting} x {without, with the seen-moving rule} of the moved-vector
group sampler (task card cards/PR8b_ablation_seen_moving_rule.md; decision C29, C30, C30a). EXPLORATORY, TRAIN dev only (126
recordings), CPU only, ONE process, stored files only; edits nothing existing (new files only; refuses to overwrite its table).
Everything except the group ORDER is reused unchanged from code/pr8_sampler.py (groups, take, ci) and code/sys_belief_m.py
(members, grouping, sel pins, future-1 construction, metrics). One ordering function covers the four cells:
  key per group = (valid, log sum w + [gate] sum_{not seen moving} m log g + (1-m) log(1-g), heaviest w, -lowest index), sorted desc;
  valid = [rule] moved-vector moves every object seen moving (if no group is valid, all count as valid; = pr8 order_g), else True.
  (gate=0, rule=0) must equal pr8 order_w and (gate=1, rule=1) must equal pr8 order_g(T=1); checked per recording.
Two families, the same 4 cells in each:
  A 'plain' (S2/S3 of PR8): futures = take(G, order, 4).
  B 'f1'    (SYSMW/SYS-M): future 1 = stored SYS sample 0 (its group first, f1 leading), then groups in the cell's order, skipping
            the moved-vector of future 1. Future 1 is the same member in all four B cells.
Golden (before anything is written): +0 S3-S2 cov_K4 +.119 [.063, .175]; SYS-M - SYSMW +.063 [.024, .111] (3 decimals); cell
coverages S2 .230, S3 .349, SYSMW .270, SYS-M .333 (+0); the B cells WR/GR equal stored sys/belief3/{SYSMW,SYSM} member_index.
    PYTHONPATH=$B/deps/code/rfr-v2-stage0 $B/env/rfr/bin/python pr8b_ablation.py [--dry]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief2 as S2             # noqa: E402
import pr8_sampler as P8             # noqa: E402

OO = E.OO
POINTS = (0, 2, 8)
BOOT = 10000
CELLS = ('WN', 'WR', 'GN', 'GR')     # W/G = weights only / gate weighting; N/R = without / with the seen-moving rule
CELLDEF = {'WN': (0, 0), 'WR': (0, 1), 'GN': (1, 0), 'GR': (1, 1)}
FAMS = ('plain', 'f1')
NAMEMAP = {('plain', 'WN'): 'S2 MODES-W', ('plain', 'GR'): 'S3 MODES-G', ('f1', 'WN'): 'SYSMW', ('f1', 'GR'): 'SYS-M'}
GOLD = {('plain', 'cov_K4'): (.119, .063, .175), ('f1', 'cov_K4'): (.063, .024, .111)}
GOLDCELL = {('plain', 'WN'): .230, ('plain', 'GR'): .349, ('f1', 'WN'): .270, ('f1', 'GR'): .333}
T_OUT = OO + '/tables/pr8b_gate_vs_rule.csv'
SCR = '/tmp/claude-115815/s/063536345239/scratchpad'


def order_x(G, M, w, g, und, vis, gate, rule):
    lg1, lg0 = np.log(np.clip(g, 1e-9, 1 - 1e-9)), np.log(np.clip(1 - g, 1e-9, 1 - 1e-9))
    keys, nvalid = [], 0
    for m in G:
        mv = M[m[0]]
        ll = float((mv[und] * lg1[und] + (~mv[und]) * lg0[und]).sum()) if gate else 0.0
        sw = w[m].sum()
        lm = (np.log(sw) if sw > 0 else -np.inf) + ll
        valid = bool(mv[vis].all()) if rule else True
        nvalid += valid
        keys.append((valid, lm, w[m[0]], -m[0]))
    if nvalid == 0:
        keys = [(True,) + k[1:] for k in keys]
    o = sorted(range(len(G)), key=lambda i: tuple(-x if not isinstance(x, bool) else -int(x) for x in keys[i]))
    return o, nvalid == 0


def run_point(k, CHK):
    its = E.items_for(k)
    rows = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % k))['rows']
    vset = S2.video_set(k)
    recs = sorted(its); n = len(recs)
    V, X = {}, {}
    cnt = dict(eq_w=0, eq_g=0, noval=0, stored_w=0, stored_g=0)
    chg = {(f, c): 0 for f in FAMS for c in ('W', 'G')}          # recordings where the rule changes the 4-member set
    viol = {(f, c): 0 for f in FAMS for c in CELLS}              # recordings where some future leaves a seen-moving object unmoved
    for i, s in enumerate(recs):
        it = its[s]; item = it['item']
        rs = [r for r in rows if r['scene'] == s]
        objs = [int(r['object']) for r in rs]
        y = np.array([int(r['y']) for r in rs]).astype(bool)
        g = np.array([float(r['p_star']) for r in rs])
        vis = np.array([r['s'] == 'mover' for r in rs]); und = ~vis
        sel = np.array([(s, o) in vset for o in objs])
        d0 = C.prep_item(it, rs, 'A0')
        N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5; w = d0['w']
        z = np.load(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item))
        assert [int(o) for o in z['objects']] == objs
        G = P8.groups(M, w)
        ninv = sum(int(not M[m_[0]][vis].all()) for m_ in G)
        cnt['rec_inv'] = cnt.get('rec_inv', 0) + int(ninv > 0)
        cnt['n_inv'] = cnt.get('n_inv', 0) + ninv
        cnt['n_grp'] = cnt.get('n_grp', 0) + len(G)
        cnt['n_vis'] = cnt.get('n_vis', 0) + int(vis.sum())
        O = {}
        for c in CELLS:
            O[c], nv = order_x(G, M, w, g, und, vis, *CELLDEF[c])
            if c == 'GR':
                cnt['noval'] += int(nv)
        cnt['eq_w'] += int(O['WN'] == P8.order_w(G, w))
        cnt['eq_g'] += int(O['GR'] == P8.order_g(G, M, w, g, und, vis, 1)[0])
        f1 = int(z['member_index'][0]); kb1 = M[f1].tobytes()
        g1 = [m_ for m_ in G if M[m_[0]].tobytes() == kb1][0]
        first = np.r_[f1, g1[g1 != f1]]
        D = {}
        for c in CELLS:
            D[('plain', c)], _ = P8.take(G, O[c], 4)
            G6 = [first] + [G[gi] for gi in O[c] if M[G[gi][0]].tobytes() != kb1]
            D[('f1', c)], _ = P8.take(G6, range(len(G6)), 4)
        for nm, c in (('SYSMW', 'WN'), ('SYSM', 'GR')):
            zz = np.load(OO + '/sys/belief3/%s/p%d/%s_K4.npz' % (nm, k, item))
            cnt['stored_w' if c == 'WN' else 'stored_g'] += int(np.array_equal(np.asarray(zz['member_index']), D[('f1', c)]))
        for f in FAMS:
            for cw in ('W', 'G'):
                chg[(f, cw)] += int(set(D[(f, cw + 'N')].tolist()) != set(D[(f, cw + 'R')].tolist()))
            for c in CELLS:
                viol[(f, c)] += int((~M[D[(f, c)]][:, vis]).any())
        Ms = M[:, sel]; ys = y[sel]; mm = (Ms != ys[None]).sum(1)
        for f in FAMS:
            for c in CELLS:
                idx = D[(f, c)]
                V.setdefault((f, c, 'cov_K4'), np.zeros(n))[i] = float(mm[idx].min() == 0)
                Mm = Ms[idx]
                V.setdefault((f, c, 'distinct_K4'), np.zeros(n))[i] = len({x.tobytes() for x in Mm})
                V.setdefault((f, c, 'distinct_K4_allobj'), np.zeros(n))[i] = len({M[m].tobytes() for m in idx})
                sh = Mm.mean(0)
                X.setdefault((f, c), np.zeros((n, 4)))[i] = [sh[ys].sum(), ys.sum(), sh[~ys].sum(), (~ys).sum()]
    CHK.append('%d,ordering WN = pr8 order_w,%d/%d' % (k, cnt['eq_w'], n))
    CHK.append('%d,ordering GR = pr8 order_g(T=1),%d/%d' % (k, cnt['eq_g'], n))
    CHK.append('%d,f1 WN members = stored SYSMW npz,%d/%d' % (k, cnt['stored_w'], n))
    CHK.append('%d,f1 GR members = stored SYSM npz,%d/%d' % (k, cnt['stored_g'], n))
    CHK.append('%d,recordings with no group moving every seen-moving object,%d' % (k, cnt['noval']))
    CHK.append('%d,seen-moving objects (all objects); recordings with >=1 contradicting group; contradicting / all groups,%d; %d; %d / %d'
               % (k, cnt['n_vis'], cnt['rec_inv'], cnt['n_inv'], cnt['n_grp']))
    for (f, cw), v in chg.items():
        CHK.append('%d,%s %s: recordings where the rule changes the four members,%d' % (k, f, cw, v))
    for (f, c), v in viol.items():
        CHK.append('%d,%s %s: recordings with a future leaving a seen-moving object unmoved,%d' % (k, f, c, v))
    ok = cnt['eq_w'] == n and cnt['eq_g'] == n and cnt['stored_w'] == n and cnt['stored_g'] == n
    return recs, V, X, ok


def table(k, recs, V, X, lines, S):
    n = len(recs)
    bidx = np.random.default_rng(0).integers(0, n, size=(BOOT, n))

    def put(kind, f, row, met, pt, bs):
        lo, hi = P8.ci(bs)
        lines.append('%d,%s,%s,%s,%s,%.4f,%.4f,%.4f,%d' % (k, kind, f, row, met, pt, lo, hi, n))
        S[(k, f, row, met)] = (float(pt), float(lo), float(hi))
    for f in FAMS:
        for c in CELLS:
            for met in ('cov_K4', 'distinct_K4', 'distinct_K4_allobj'):
                v = V[(f, c, met)]
                put('cell', f, c, met, v.mean(), v[bidx].mean(1))
            pt, bs = S2.agg(X[(f, c)], None), S2.agg(X[(f, c)], bidx)
            for j, met in enumerate(('H_fut1to4', 'F_fut1to4', 'dprime_fut1to4')):
                put('cell', f, c, met, pt[j], bs[:, j])
        # paired effects: (+1, -1, ...) contrasts over cells
        EFF = {'score|no rule (GN-WN)': {'GN': 1, 'WN': -1}, 'score|rule (GR-WR)': {'GR': 1, 'WR': -1},
               'rule|weights (WR-WN)': {'WR': 1, 'WN': -1}, 'rule|score (GR-GN)': {'GR': 1, 'GN': -1},
               'interaction (GR-WR)-(GN-WN)': {'GR': 1, 'WR': -1, 'GN': -1, 'WN': 1},
               'both (GR-WN)': {'GR': 1, 'WN': -1}}
        for en, cf in EFF.items():
            for met in ('cov_K4', 'distinct_K4'):
                dv = sum(a * V[(f, c, met)] for c, a in cf.items())
                put('diff', f, en, met, dv.mean(), dv[bidx].mean(1))
            pt = sum(a * S2.agg(X[(f, c)], None) for c, a in cf.items())
            bs = sum(a * S2.agg(X[(f, c)], bidx) for c, a in cf.items())
            for j, met in enumerate(('H_fut1to4', 'F_fut1to4', 'dprime_fut1to4')):
                put('diff', f, en, met, pt[j], bs[:, j])


def main():
    dry = '--dry' in sys.argv
    if os.path.exists(T_OUT) and not dry:
        sys.exit('refusing to overwrite ' + T_OUT)
    t0 = time.time()
    CHK, lines, S, okall = [], ['point,kind,family,row,metric,value,lo,hi,n_rec'], {}, True
    for k in POINTS:
        recs, V, X, ok = run_point(k, CHK)
        okall &= ok
        table(k, recs, V, X, lines, S)
        print('+%d done %.0fs' % (k, time.time() - t0), flush=True)
    for (f, met), t in GOLD.items():
        got = S[(0, f, 'both (GR-WN)', met)]
        r = tuple(round(x, 3) for x in got)
        okg = all(abs(a - b) < 1e-9 for a, b in zip(r, t))
        okall &= okg
        CHK.append('0,golden %s GR-WN %s,%+.4f [%+.4f %+.4f] target %+.3f [%+.3f %+.3f] %s' % (f, met, *got, *t, 'equal' if okg else 'DIFFERENT'))
    for (f, c), t in GOLDCELL.items():
        v = S[(0, f, c, 'cov_K4')][0]
        okc = abs(round(v, 3) - t) < 1e-9
        okall &= okc
        CHK.append('0,golden %s %s cov_K4,%.4f target %.3f %s' % (f, c, v, t, 'equal' if okc else 'DIFFERENT'))
    print('\n'.join(CHK), flush=True)
    text = ('# PR8b 2 x 2: weighting (W = weights only, G = weights x gate likelihood) x seen-moving rule (N without, R with); '
            'code/pr8b_ablation.py. TRAIN dev, 126 recordings, scored on the 1,007 pin set (distinct_K4_allobj: all objects); K = 4; '
            'family plain = PR8 S2/S3 style, family f1 = SYSMW/SYS-M style (future 1 = stored SYS sample 0 in all four cells); '
            'recording bootstrap 10,000 default_rng(0), one index matrix per point; kind=diff rows are paired. EXPLORATORY.\n'
            + '\n'.join(lines) + '\n\n# checks\n' + '\n'.join(CHK) + '\n')
    if dry or not okall:
        open(SCR + '/pr8b_dry.csv', 'w').write(text)
        sys.exit('dry run or check failed: written to scratchpad only (ok=%s)' % okall)
    with open(T_OUT, 'x') as fh:
        fh.write(text)
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for f in FAMS:
            for c in CELLS:
                gate, rule = CELLDEF[c]
                d = dict(time=time.strftime('%F %T'), method='PR8b-%s-%s' % (f, c), probe=True, exploratory=True, teacher='A0',
                         family=f, gate_weighting=bool(gate), seen_moving_rule=bool(rule), same_as=NAMEMAP.get((f, c)),
                         points=list(POINTS), source='code/pr8b_ablation.py')
                for k in POINTS:
                    d['p%d_cov_K4' % k] = [round(x, 4) for x in S[(k, f, c, 'cov_K4')]]
                    d['p%d_distinct_K4' % k] = round(S[(k, f, c, 'distinct_K4')][0], 4)
                    d['p%d_H_F_dprime_fut1to4' % k] = [round(S[(k, f, c, m)][0], 4) for m in ('H_fut1to4', 'F_fut1to4', 'dprime_fut1to4')]
                fh.write(json.dumps(d) + '\n')
    print('written %s (%.0fs)' % (T_OUT, time.time() - t0))


if __name__ == '__main__':
    main()
