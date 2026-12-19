"""PR8 sampler frontier probe (task card cards/PR8_probe_sampler_frontier.md; decision.md C22, C27). PROBE, exploratory, TRAIN dev
only, CPU only, single process; stored files only. Choices fixed in methods/pr8_sampler_frontier.md before computing.
Reuses code/pr1b_coverage.py (draw_a, draw_b, sysK), code/pr1_headroom.py / pr6_gate_threshold.py conventions (C.prep_item member
matrix, S2.agg, S2.video_set, stored tau). Writes tables/pr8_sampler_frontier.csv (refuses to overwrite), appends one line per
candidate to logs/method_variants.jsonl.
    PYTHONPATH=$B/deps/code/rfr-v2-stage0 $B/env/rfr/bin/python pr8_sampler.py
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief2 as S2             # noqa: E402
import pr1b_coverage as P1B          # noqa: E402

H = E.H
OO = E.OO
POINTS = (0, 2, 8)
KS = (1, 2, 4, 8)
TS = (1, 2, 4, 8)
BOOT = 10000
CANDS = ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6')
NAMES = {'S0': 'SYSTEM', 'S1': 'NAIVE', 'S2': 'MODES-W', 'S3': 'MODES-G', 'S4': 'MODES-G-T', 'S5': 'BERN', 'S6': 'HARD+MODES'}
GOLD3 = {0: (0.6065, 0.1908), 2: (0.7644, 0.1793), 8: (0.9198, 0.0543)}
GOLDCOV = {0: (0.0873, 0.1984), 2: (0.1825, 0.3889)}
T_OUT = OO + '/tables/pr8_sampler_frontier.csv'
SCR = '/tmp/claude-115815/s/063536345239/scratchpad'


def groups(M, w):
    """distinct moved-vectors -> list of member-index arrays (each sorted by weight desc, then index), group sum w, heaviest w"""
    _, inv = np.unique(M, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    G = []
    for gi in range(inv.max() + 1):
        mem = np.where(inv == gi)[0]
        mem = mem[np.lexsort((mem, -w[mem]))]
        G.append(mem)
    return G


def take(G, order, K):
    """one member per group in the given order (heaviest); if fewer groups than K, cycle taking next heaviest members"""
    out, depth, filled = [], 0, False
    while len(out) < K:
        added = False
        for gi in order:
            if depth < len(G[gi]):
                out.append(G[gi][depth]); added = True; filled |= depth > 0
                if len(out) == K:
                    break
        if not added:
            break
        depth += 1
    return np.array(out), filled


def order_w(G, w):
    key = [(-w[m].sum(), -w[m[0]], m[0]) for m in G]
    return sorted(range(len(G)), key=lambda i: key[i])


def order_g(G, M, w, g, und, vis, T):
    lg1, lg0 = np.log(np.clip(g, 1e-9, 1 - 1e-9)), np.log(np.clip(1 - g, 1e-9, 1 - 1e-9))
    keys, nvalid = [], 0
    for m in G:
        mv = M[m[0]]
        ll = float((mv[und] * lg1[und] + (~mv[und]) * lg0[und]).sum())
        sw = w[m].sum()
        lm = (np.log(sw) if sw > 0 else -np.inf) + ll / T
        valid = bool(mv[vis].all())
        nvalid += valid
        keys.append((valid, lm, w[m[0]], -m[0]))
    if nvalid == 0:
        keys = [(True,) + k[1:] for k in keys]
    o = sorted(range(len(G)), key=lambda i: tuple(-x if not isinstance(x, bool) else -int(x) for x in keys[i]))
    return o, nvalid == 0


def bern_draw(M, w, g, und, vis, item, K):
    rng = np.random.default_rng([0, zlib.crc32(item.encode())])
    out = []
    for _ in range(K):
        d = vis.copy()
        u = rng.uniform(size=len(g))
        d[und] = u[und] < g[und]
        mis = (M != d[None]).sum(1)
        at = np.where(mis == mis.min())[0]
        at = at[np.lexsort((at, -w[at]))]
        out.append(at[0])
    return np.array(out)


def ci(v, axis=0):
    return np.nanpercentile(v, 2.5, axis=axis), np.nanpercentile(v, 97.5, axis=axis)


def run_point(k, OUT, DIFF, CHK, LOG):
    floor = H.d_floor()
    its = E.items_for(k)
    rows = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % k))['rows']
    lg = json.load(open(OO + '/sys/belief3/SYS/p%d/_log.json' % k))
    tau = {int(j): v['SYS'] for j, v in lg['tau_per_fold'].items()}
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
    fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
    vset = S2.video_set(k)
    recs = sorted(its)
    R = {}                      # per recording data
    chk_d = chk_sh = 0; nfill = {c: 0 for c in CANDS}; n_noval = 0; chk_stored = 0.0; nviol = {'S3': 0, 'S6': 0}
    for s in recs:
        it = its[s]; item = it['item']
        rs = [r for r in rows if r['scene'] == s]
        objs = [int(r['object']) for r in rs]
        y = np.array([int(r['y']) for r in rs]).astype(bool)
        g = np.array([float(r['p_star']) for r in rs]); q = np.array([float(r['q']) for r in rs])
        vis = np.array([r['s'] == 'mover' for r in rs]); und = ~vis
        fold = int(rs[0]['fold']); assert all(int(r['fold']) == fold for r in rs)
        for r, o in zip(rs, objs):
            assert float(r['y']) == float(fr[(s, o)]['outcome']) and (fr[(s, o)]['split'] == 'visible') == (r['s'] == 'mover')
        sel = np.array([(s, o) in vset for o in objs])
        d0 = C.prep_item(it, rs, 'A0')
        N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5; w = d0['w']
        z = np.load(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item))
        assert [int(o) for o in z['objects']] == objs
        dsys = vis | (g >= tau[fold])
        chk_d += int((np.asarray(z['d']).astype(bool) != dsys).sum())
        mis_d = (M != dsys[None]).sum(1)
        G = groups(M, w)
        D = {}
        for K in KS:
            D[('S0', K)] = np.asarray(z['member_index']) if K == 4 else P1B.draw_a(mis_d, w, item, K)
            D[('S1', K)] = P1B.draw_b(w, item, K)
        ow = order_w(G, w)
        og = {}
        for T in TS:
            og[T], nv = order_g(G, M, w, g, und, vis, T)
        n_noval += int(nv)
        b8 = bern_draw(M, w, g, und, vis, item, max(KS))
        # S6 order: system first member, then S3 groups with new moved-vectors
        f1 = int(z['member_index'][0]); kb1 = M[f1].tobytes()
        g1 = [m_ for m_ in G if M[m_[0]].tobytes() == kb1][0]
        G6 = [np.r_[f1, g1[g1 != f1]]] + [G[gi] for gi in og[1] if M[G[gi][0]].tobytes() != kb1]
        ngrp6 = len(G6)
        for K in KS:
            D[('S2', K)], f2 = take(G, ow, K)
            D[('S3', K)], f3 = take(G, og[1], K)
            for T in TS:
                D[('S4T%d' % T, K)], _ = take(G, og[T], K)
            D[('S5', K)] = b8[:K]
            D[('S6', K)], f6 = take(G6, range(ngrp6), K)
            if K == 4:
                nfill['S2'] += int(f2); nfill['S3'] += int(f3); nfill['S6'] += int(f6)
                for c_ in ('S3', 'S6'):
                    nviol[c_] += int((~M[D[(c_, 4)]][:, vis]).any())
        Ms = M[:, sel]; ys = y[sel]
        mm = (Ms != ys[None]).sum(1)
        R[s] = dict(item=item, fold=fold, D=D, M=Ms, y=ys, mm=mm, g=g[sel], q=q[sel], und=und[sel],
                    keys=[(s, o) for o, a in zip(objs, sel) if a])
        # golden share check against stored samples (S2.shares) for S0 first three
        truth = dict(np.load(it['sealed']))
        sh = S2.shares(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item), truth, floor, 3)
        for j, o in enumerate([o for o, a in zip(objs, sel) if a]):
            chk_stored = max(chk_stored, abs(M[z['member_index'][:3]][:, sel][:, j].mean() - sh[o]))
    CHK.append('%d,S0_d_from_g_tau_vs_stored_d_mismatched_pins,%d' % (k, chk_d))
    CHK.append('%d,max_abs_S0_K3_share_member_matrix_vs_stored_samples,%.3g' % (k, chk_stored))
    CHK.append('%d,recordings_no_valid_S3_group,%d' % (k, n_noval))
    for c in ('S2', 'S3', 'S6'):
        CHK.append('%d,%s_K4_fewer_than_4_groups_recordings,%d' % (k, c, nfill[c]))
    for c in ('S3', 'S6'):
        CHK.append('%d,%s_K4_some_future_contradicts_seen_moving_recordings,%d' % (k, c, nviol[c]))
    CHK.append('%d,recordings_without_not_seen_moving_pin_on_1007,%d' % (k, sum(int(not R[s]['und'].any()) for s in recs)))
    # S4: T per held-out fold chosen on other folds (exact K=4 coverage on the 1,007 pins)
    covT = {T: {s: float(R[s]['mm'][R[s]['D'][('S4T%d' % T, 4)]].min() == 0) for s in recs} for T in TS}
    Tsel = {}
    for j in sorted({R[s]['fold'] for s in recs}):
        oth = [s for s in recs if R[s]['fold'] != j]
        sc = {T: np.mean([covT[T][s] for s in oth]) for T in TS}
        Tsel[j] = max(TS, key=lambda T: (sc[T], -T))
        CHK.append('%d,S4_fold%d_T_chosen,%d (other-fold K4 coverage %s)' % (k, j, Tsel[j], ' '.join('T%d:%.4f' % (T, sc[T]) for T in TS)))
    for s in recs:
        for K in KS:
            R[s]['D'][('S4', K)] = R[s]['D'][('S4T%d' % Tsel[R[s]['fold']], K)]
    # per-recording metrics
    split = {q_: fr[q_]['split'] for q_ in fr}
    nrec = len(recs)
    bidx = np.random.default_rng(0).integers(0, nrec, size=(BOOT, nrec))
    V = {}   # (cand, metric) -> per-rec array
    X = {}   # (cand, nfut, subset) -> (nrec,4)
    BR = {}  # (cand, subset) -> (nrec,2) [sum sq err, n]
    for c in CANDS + ('gate_g', 'physics_q'):
        for sub in ('all', 'not_seen_moving'):
            BR[(c, sub)] = np.zeros((nrec, 2))
    for c in CANDS:
        for nf in (4, 1):
            for sub in ('all', 'not_seen_moving'):
                X[(c, nf, sub)] = np.zeros((nrec, 4))
    for i, s in enumerate(recs):
        r = R[s]
        for c in CANDS:
            for K in KS:
                v = r['mm'][r['D'][(c, K)]].min()
                V.setdefault((c, 'cov_K%d' % K), np.zeros(nrec))[i] = float(v == 0)
                V.setdefault((c, 'near_K%d' % K), np.zeros(nrec))[i] = float(v <= 1)
            idx = r['D'][(c, 4)]
            Mm = r['M'][idx]
            V.setdefault((c, 'distinct_K4'), np.zeros(nrec))[i] = len({x.tobytes() for x in Mm})
            V.setdefault((c, 'pair_hamming_K4'), np.zeros(nrec))[i] = np.mean([(Mm[a] != Mm[b]).sum() for a in range(4) for b in range(a + 1, 4)])
            for nf in (4, 1):
                sh = Mm[:nf].mean(0)
                for sub in ('all', 'not_seen_moving'):
                    m = np.ones(len(sh), bool) if sub == 'all' else r['und']
                    A = X[(c, nf, sub)][i]
                    A[0] += sh[m & r['y']].sum(); A[1] += (m & r['y']).sum(); A[2] += sh[m & ~r['y']].sum(); A[3] += (m & ~r['y']).sum()
            sh4 = Mm.mean(0)
            for sub in ('all', 'not_seen_moving'):
                m = np.ones(len(sh4), bool) if sub == 'all' else r['und']
                BR[(c, sub)][i] += [((sh4[m] - r['y'][m]) ** 2).sum(), m.sum()]
        for c, p_ in (('gate_g', np.where(~r['und'], 1.0, r['g'])), ('physics_q', r['q'])):
            for sub in ('all', 'not_seen_moving'):
                m = np.ones(len(p_), bool) if sub == 'all' else r['und']
                BR[(c, sub)][i] += [((p_[m] - r['y'][m]) ** 2).sum(), m.sum()]
    # golden K3 for S0 (stored member_index[:3], 1,007 pins, all objects)
    A3 = np.zeros((nrec, 4))
    for i, s in enumerate(recs):
        sh = R[s]['M'][R[s]['D'][('S0', 4)][:3]].mean(0); y_ = R[s]['y']
        A3[i] += [sh[y_].sum(), y_.sum(), sh[~y_].sum(), (~y_).sum()]
    g3 = S2.agg(A3, None)
    ok3 = abs(round(float(g3[0]), 4) - GOLD3[k][0]) < 1e-9 and abs(round(float(g3[1]), 4) - GOLD3[k][1]) < 1e-9
    CHK.append('%d,golden_S0_K3_H_F,%.4f %.4f target %.4f %.4f %s' % (k, g3[0], g3[1], *GOLD3[k], 'equal' if ok3 else 'DIFFERENT'))
    if k in GOLDCOV:
        a, b = V[('S0', 'cov_K4')].mean(), V[('S1', 'cov_K4')].mean()
        okc = abs(round(a, 4) - GOLDCOV[k][0]) < 1e-9 and abs(round(b, 4) - GOLDCOV[k][1]) < 1e-9
        CHK.append('%d,golden_cov_K4_S0_S1,%.4f %.4f target %.4f %.4f %s' % (k, a, b, *GOLDCOV[k], 'equal' if okc else 'DIFFERENT'))
    print('\n'.join(c for c in CHK if c.startswith('%d,' % k)), flush=True)
    # table rows
    summ = {}

    def put(c, metric, pt, bs):
        lo, hi = ci(bs)
        OUT.append('%d,%s,%s,%s,%.4f,%.4f,%.4f' % (k, c, NAMES.get(c, c), metric, pt, lo, hi))
        summ[(c, metric)] = (float(pt), float(lo), float(hi))

    def brier(Bv, idx):
        return Bv[:, 0].sum() / Bv[:, 1].sum() if idx is None else Bv[idx][..., 0].sum(-1) / Bv[idx][..., 1].sum(-1)
    for c in CANDS:
        for (cc, met), v in V.items():
            if cc == c:
                put(c, met, v.mean(), v[bidx].mean(1))
        for nf in (4, 1):
            for sub in ('all', 'not_seen_moving'):
                A = X[(c, nf, sub)]
                pt, bs = S2.agg(A, None), S2.agg(A, bidx)
                for j, met in enumerate(('H', 'F', 'dprime')):
                    put(c, '%s_fut%s_%s' % (met, '1to4' if nf == 4 else '1', sub), pt[j], bs[:, j])
        for sub in ('all', 'not_seen_moving'):
            put(c, 'brier_K4_' + sub, brier(BR[(c, sub)], None), brier(BR[(c, sub)], bidx))
    for c in ('gate_g', 'physics_q'):
        for sub in ('all', 'not_seen_moving'):
            put(c, 'brier_' + sub, brier(BR[(c, sub)], None), brier(BR[(c, sub)], bidx))
    # paired differences vs S0 and S1
    for ref in ('S0', 'S1'):
        for c in CANDS:
            if c == ref:
                continue
            for met in ['cov_K%d' % K for K in KS] + ['near_K4', 'distinct_K4', 'pair_hamming_K4']:
                dv = V[(c, met)] - V[(ref, met)]
                lo, hi = ci(dv[bidx].mean(1))
                DIFF.append('%d,%s-%s,%s,%+.4f,%+.4f,%+.4f' % (k, c, ref, met, dv.mean(), lo, hi))
                summ[('%s-%s' % (c, ref), met)] = (float(dv.mean()), float(lo), float(hi))
            for sub in ('all', 'not_seen_moving'):
                pt = S2.agg(X[(c, 4, sub)], None) - S2.agg(X[(ref, 4, sub)], None)
                bs = S2.agg(X[(c, 4, sub)], bidx) - S2.agg(X[(ref, 4, sub)], bidx)
                lo, hi = ci(bs)
                for j, met in enumerate(('H', 'F', 'dprime')):
                    DIFF.append('%d,%s-%s,%s_fut1to4_%s,%+.4f,%+.4f,%+.4f' % (k, c, ref, met, sub, pt[j], lo[j], hi[j]))
                    summ[('%s-%s' % (c, ref), '%s_fut1to4_%s' % (met, sub))] = (float(pt[j]), float(lo[j]), float(hi[j]))
                bp = brier(BR[(c, sub)], None) - brier(BR[(ref, sub)], None)
                lo, hi = ci(brier(BR[(c, sub)], bidx) - brier(BR[(ref, sub)], bidx))
                DIFF.append('%d,%s-%s,brier_K4_%s,%+.4f,%+.4f,%+.4f' % (k, c, ref, sub, bp, lo, hi))
                summ[('%s-%s' % (c, ref), 'brier_K4_' + sub)] = (float(bp), float(lo), float(hi))
    # card conditions
    for c in CANDS[1:]:
        c1 = summ[('%s-S0' % c, 'cov_K4')][1] > 0
        c2 = summ[(c, 'dprime_fut1to4_all')][0] >= summ[('S0', 'dprime_fut1to4_all')][0] - 0.15
        c3 = summ[(c, 'F_fut1to4_all')][0] <= summ[('S0', 'F_fut1to4_all')][0] + 0.03
        CHK.append('%d,conditions_%s,covCI>0=%s;dprime_within_0.15=%s;F_within_.03=%s;all_three=%s' % (k, c, c1, c2, c3, c1 and c2 and c3))
        summ[(c, 'conditions')] = (c1, c2, c3)
    summ['Tsel'] = Tsel
    LOG[k] = summ


def main():
    if os.path.exists(T_OUT) and not os.environ.get('PR8_DRY'):
        sys.exit('refusing to overwrite ' + T_OUT)
    OUT = ['point,cand,name,metric,value,lo,hi']
    DIFF = ['point,diff,metric,value,lo,hi']
    CHK, LOG = [], {}
    t0 = time.time()
    for k in POINTS:
        run_point(k, OUT, DIFF, CHK, LOG)
        print('+%d done %.0fs' % (k, time.time() - t0), flush=True)
    text = ('# PR8 sampler frontier (PROBE, exploratory; code/pr8_sampler.py; methods/pr8_sampler_frontier.md). 1,007 pins; K4 = 4 futures\n'
            + '\n'.join(OUT) + '\n\n' + '\n'.join(DIFF) + '\n\n# checks / conditions\n' + '\n'.join(CHK) + '\n')
    if any('DIFFERENT' in c for c in CHK) or os.environ.get('PR8_DRY'):
        open(SCR + '/pr8_dry.csv', 'w').write(text)
        print('\n'.join(CHK))
        sys.exit('golden check failed or dry run: written to scratchpad only')
    with open(T_OUT, 'x') as fh:
        fh.write(text)
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for c in CANDS:
            d = dict(time=time.strftime('%F %T'), method='PR8-%s-%s' % (c, NAMES[c]), probe=True, teacher='A0', points=list(POINTS))
            for k in POINTS:
                S = LOG[k]
                d['p%d_cov_K4' % k] = [round(x, 4) for x in S[(c, 'cov_K4')]]
                d['p%d_near_K4' % k] = round(S[(c, 'near_K4')][0], 4)
                d['p%d_H_F_dprime_fut1to4' % k] = [round(S[(c, m + '_fut1to4_all')][0], 4) for m in ('H', 'F', 'dprime')]
                d['p%d_distinct_K4' % k] = round(S[(c, 'distinct_K4')][0], 4)
                d['p%d_brier_K4' % k] = round(S[(c, 'brier_K4_all')][0], 4)
                if c != 'S0':
                    d['p%d_minus_S0_cov_K4' % k] = [round(x, 4) for x in S[('%s-S0' % c, 'cov_K4')]]
                    d['p%d_card_conditions_cov_dprime_F' % k] = [bool(x) for x in S[(c, 'conditions')]]
                if c == 'S4':
                    d['p%d_T_per_fold' % k] = {str(j): T for j, T in S['Tsel'].items()}
            d['source'] = 'code/pr8_sampler.py'
            fh.write(json.dumps(d) + '\n')
    print(text)


if __name__ == '__main__':
    main()
