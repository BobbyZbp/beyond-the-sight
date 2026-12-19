"""SYS-M: the system's four DISTINCT futures (decision.md C29, C30; task card cards/A6_physics_sysm.md). CPU only, ONE process,
TRAIN dev only (126 recordings), stored files only; edits nothing existing (new files only, refuses to overwrite).
The rule is candidate S6 of probe PR8, reused from code/pr8_sampler.py (groups, take, order_g, order_w; nothing re-invented):
  future 1 = stored SYS sample 0 (sys/belief3/SYS); futures 2-4 = heaviest member of each moved-vector group in S3 order
  (log mass = log sum w + sum over not-seen-moving objects of m log g + (1-m) log(1-g); groups contradicting a seen-moving object
  ranked after all valid ones = mass 0, unless none valid), only moved-vectors not already drawn; fill = PR8 cycling.
  SYSMW (= S6W of V11): the same with groups ordered by weight mass only (pr8 order_w).
Golden checks (all must pass before any output is written): future 1 = stored SYS sample 0 126/126 at each point; K = 4 joint
coverage SYS-M .333 / .532, SYSMW .270 / .508; H / F / d' over the four futures .524/.167/1.03 (+0), .710/.167/1.52 (+2).
Outputs: sys/belief3/{SYSM,SYSMW}/p{0,2,8}/<item>_K4.npz (+ _log.json), tables/sys_futures.csv, demo/futures_sysm.json,
sys/states/SYSM_A0 (schematic pictures, futures 2-4, 24 demo recordings, +0/+2; s0 = symlink to SYS_A0 s0),
two lines in logs/method_variants.jsonl.
    PYTHONPATH=$B/deps/code/rfr-v2-stage0 $B/env/rfr/bin/python sys_belief_m.py [--dry]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief2 as S2             # noqa: E402
import pr1b_coverage as P1B          # noqa: E402
import pr8_sampler as P8             # noqa: E402

OO = E.OO
POINTS = (0, 2, 8)
KS = (1, 2, 4)
BOOT = 10000
ROWS = ('SYS', 'NAIVE', 'SYS-M', 'SYSMW')
DIRS = {'SYS-M': OO + '/sys/belief3/SYSM', 'SYSMW': OO + '/sys/belief3/SYSMW'}
GOLD = {0: dict(covM=.333, covW=.270, HFD=(.524, .167, 1.03)), 2: dict(covM=.532, covW=.508, HFD=(.710, .167, 1.52))}
T_OUT = OO + '/tables/sys_futures.csv'
J_OUT = OO + '/demo/futures_sysm.json'
ST = OO + '/sys/states'


def dev_list():
    return sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])


def log_mass(G, M, w, g, und):
    """PR8 S3 log mass per group (same formula as pr8_sampler.order_g, T = 1), for display only; the order comes from order_g."""
    lg1, lg0 = np.log(np.clip(g, 1e-9, 1 - 1e-9)), np.log(np.clip(1 - g, 1e-9, 1 - 1e-9))
    out = []
    for m in G:
        mv = M[m[0]]; sw = w[m].sum()
        out.append((np.log(sw) if sw > 0 else -np.inf) + float((mv[und] * lg1[und] + (~mv[und]) * lg0[und]).sum()))
    return np.array(out)


def run_point(k):
    its = E.items_for(k)
    rows = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % k))['rows']
    vset = S2.video_set(k)
    R = {}
    for s in sorted(its):
        it = its[s]; item = it['item']
        rs = [r for r in rows if r['scene'] == s]
        objs = [int(r['object']) for r in rs]
        y = np.array([int(r['y']) for r in rs]).astype(bool)
        g = np.array([float(r['p_star']) for r in rs])
        vis = np.array([r['s'] == 'mover' for r in rs]); und = ~vis
        sel = np.array([(s, o) in vset for o in objs])
        d0 = C.prep_item(it, rs, 'A0')
        N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5; w = d0['w']
        zp = OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item)
        z = np.load(zp)
        assert [int(o) for o in z['objects']] == objs
        dsys = np.asarray(z['d']).astype(bool)
        mis_d = (M != dsys[None]).sum(1)
        G = P8.groups(M, w)
        og, noval = P8.order_g(G, M, w, g, und, vis, 1)
        ow = P8.order_w(G, w)
        lm = log_mass(G, M, w, g, und)
        valid = np.array([bool(M[m[0]][vis].all()) for m in G])
        mass_g = np.where(valid | noval, np.exp(lm), 0.0)            # mass 0 for contradicting groups unless none valid
        mass_w = np.array([w[m].sum() for m in G])
        f1 = int(z['member_index'][0]); kb1 = M[f1].tobytes()
        gid = {M[m[0]].tobytes(): i for i, m in enumerate(G)}
        g1 = G[gid[kb1]]
        first = np.r_[f1, g1[g1 != f1]]
        G6 = [first] + [G[gi] for gi in og if M[G[gi][0]].tobytes() != kb1]
        G6W = [first] + [G[gi] for gi in ow if M[G[gi][0]].tobytes() != kb1]
        D = {}
        fill = {}
        for K in KS:
            D[('SYS', K)] = np.asarray(z['member_index']) if K == 4 else P1B.draw_a(mis_d, w, item, K)
            D[('NAIVE', K)] = P1B.draw_b(w, item, K)
            D[('SYS-M', K)], fill[('SYS-M', K)] = P8.take(G6, range(len(G6)), K)
            D[('SYSMW', K)], fill[('SYSMW', K)] = P8.take(G6W, range(len(G6W)), K)
        zn = np.load(OO + '/sys/naive/p%d/%s_K4.npz' % (k, item))
        R[s] = dict(item=item, objs=objs, y=y, sel=sel, vis=vis, und=und, M=M, w=w, D=D, fill=fill, z=dict(z), d0P=d0['P'], d0Q=d0['Q'],
                    gid=gid, mass={'SYS-M': mass_g, 'SYSMW': mass_w}, lm=lm, noval=noval,
                    naive_ok=bool(np.array_equal(D[('NAIVE', 4)], np.asarray(zn['member_index']))),
                    pos_ok=bool(np.allclose(d0['P'][f1], z['position'][0]) and np.allclose(d0['Q'][f1], z['quaternion'][0])))
    return R


def metrics(R):
    recs = sorted(R); n = len(recs)
    V, X = {}, {}
    for i, s in enumerate(recs):
        r = R[s]; Ms = r['M'][:, r['sel']]; ys = r['y'][r['sel']]; mm = (Ms != ys[None]).sum(1)
        for c in ROWS:
            for K in KS:
                v = mm[r['D'][(c, K)]].min()
                V.setdefault((c, 'cov_K%d' % K), np.zeros(n))[i] = float(v == 0)
            V.setdefault((c, 'near_K4'), np.zeros(n))[i] = float(mm[r['D'][(c, 4)]].min() <= 1)
            Mm = Ms[r['D'][(c, 4)]]
            V.setdefault((c, 'distinct_K4'), np.zeros(n))[i] = len({x.tobytes() for x in Mm})
            sh = Mm.mean(0)
            X.setdefault(c, np.zeros((n, 4)))[i] = [sh[ys].sum(), ys.sum(), sh[~ys].sum(), (~ys).sum()]
    return recs, V, X


def golden(R, V, X, k):
    out = []
    n = len(R)
    f1 = sum(int(R[s]['D'][('SYS-M', 4)][0] == int(R[s]['z']['member_index'][0])) for s in R)
    f1w = sum(int(R[s]['D'][('SYSMW', 4)][0] == int(R[s]['z']['member_index'][0])) for s in R)
    out.append(('p%d future1 = stored SYS sample 0 (SYS-M | SYSMW)' % k, '%d/%d | %d/%d' % (f1, n, f1w, n), f1 == n and f1w == n))
    nv = sum(R[s]['naive_ok'] for s in R)
    out.append(('p%d NAIVE K4 draw = stored sys/naive' % k, '%d/%d' % (nv, n), nv == n))
    pv = sum(R[s]['pos_ok'] for s in R)
    out.append(('p%d future1 pose = stored SYS sample 0 pose' % k, '%d/%d' % (pv, n), pv == n))
    if k in GOLD:
        a, b = V[('SYS-M', 'cov_K4')].mean(), V[('SYSMW', 'cov_K4')].mean()
        out.append(('p%d cov_K4 SYS-M, SYSMW' % k, '%.4f %.4f (target %.3f %.3f)' % (a, b, GOLD[k]['covM'], GOLD[k]['covW']),
                    round(a, 3) == GOLD[k]['covM'] and round(b, 3) == GOLD[k]['covW']))
        h, f, d = S2.agg(X['SYS-M'], None)
        t = GOLD[k]['HFD']
        out.append(('p%d SYS-M H/F/d\' four futures' % k, '%.4f %.4f %.4f (target %.3f %.3f %.2f)' % (h, f, d, *t),
                    round(h, 3) == t[0] and round(f, 3) == t[1] and round(d, 2) == t[2]))
    return out


def table(k, recs, V, X, lines, conds):
    n = len(recs)
    bidx = np.random.default_rng(0).integers(0, n, size=(BOOT, n))
    P = {}

    def put(row, met, pt, bs, kind='row'):
        lo, hi = P8.ci(bs)
        lines.append('%d,%s,%s,%s,%.4f,%.4f,%.4f,%d' % (k, kind, row, met, pt, lo, hi, n))
        P[(row, met)] = (float(pt), float(lo), float(hi))
    for c in ROWS:
        for met in ['cov_K%d' % K for K in KS] + ['near_K4', 'distinct_K4']:
            put(c, met, V[(c, met)].mean(), V[(c, met)][bidx].mean(1))
        pt, bs = S2.agg(X[c], None), S2.agg(X[c], bidx)
        for j, met in enumerate(('H_fut1to4', 'F_fut1to4', 'dprime_fut1to4')):
            put(c, met, pt[j], bs[:, j])
    for ref in ('NAIVE', 'SYS', 'SYSMW'):
        nm = 'SYS-M - ' + ref
        for met in ['cov_K%d' % K for K in KS] + ['near_K4', 'distinct_K4']:
            dv = V[('SYS-M', met)] - V[(ref, met)]
            put(nm, met, dv.mean(), dv[bidx].mean(1), 'diff')
        pt = S2.agg(X['SYS-M'], None) - S2.agg(X[ref], None)
        bs = S2.agg(X['SYS-M'], bidx) - S2.agg(X[ref], bidx)
        for j, met in enumerate(('H_fut1to4', 'F_fut1to4', 'dprime_fut1to4')):
            put(nm, met, pt[j], bs[:, j], 'diff')
    # C29 (2) conditions, as worded (values only; the commander writes the verdict)
    c1 = P[('SYS-M - NAIVE', 'cov_K4')]
    dM, dS = P[('SYS-M', 'dprime_fut1to4')][0], P[('SYS', 'dprime_fut1to4')][0]
    fM, fS = P[('SYS-M', 'F_fut1to4')][0], P[('SYS', 'F_fut1to4')][0]
    holds = (c1[1] > 0, dM >= dS - 0.15, fM <= fS + 0.03)
    conds.append('%d,%.4f,%.4f,%.4f,%s,%.4f,%.4f,%+.4f,%s,%.4f,%.4f,%+.4f,%s,%d' % (
        k, c1[0], c1[1], c1[2], holds[0], dM, dS, dM - dS, holds[1], fM, fS, fM - fS, holds[2], sum(holds)))
    return P, holds


def write_npz(k, R):
    for c, base in DIRS.items():
        pd = Path(base) / ('p%d' % k); pd.mkdir(parents=True, exist_ok=True)
        lg = {}
        for s in sorted(R):
            r = R[s]; z = r['z']; idx = r['D'][(c, 4)]
            gi = np.array([r['gid'][r['M'][m].tobytes()] for m in idx])
            mass = r['mass'][c][gi]
            tot = mass.sum()
            mnorm = mass / tot if tot > 0 else np.full(4, 0.25)
            mis = (r['M'][idx] != np.asarray(z['d']).astype(bool)[None]).sum(1)
            f = pd / ('%s_K4.npz' % r['item'])
            assert not f.exists(), f
            np.savez(f, position=r['d0P'][idx], quaternion=r['d0Q'][idx], member_index=idx, min_mismatch=int(mis.min()),
                     n_at_min=z['n_at_min'], d=z['d'], g=z['g'], tau=z['tau'], objects=z['objects'], weight=np.full(4, 0.25),
                     moved=r['M'][idx].astype(np.int64), mismatch_to_d=mis, group_mass=mass,
                     log_group_mass=(r['lm'][gi] if c == 'SYS-M' else np.log(mass)), mass_norm=mnorm,
                     group_size=np.array([int((r['M'] == r['M'][m][None]).all(1).sum()) for m in idx]),
                     fill=bool(r['fill'][(c, 4)]), rule=np.array('S6 of PR8 (code/pr8_sampler.py)' if c == 'SYS-M' else 'S6W (V11): S6 with weight-only mass'))
            lg[r['item']] = dict(scene=s, members=idx.tolist(), distinct=int(len({r['M'][m].tobytes() for m in idx})),
                                 fill=bool(r['fill'][(c, 4)]), no_valid_group=bool(r['noval']), mass_norm=[round(float(x), 4) for x in mnorm])
        tz = json.load(open(OO + '/sys/belief3/SYS/p%d/_log.json' % k))
        f = pd / '_log.json'
        assert not f.exists(), f
        json.dump(dict(point=k, teacher='A0', row=c, source='code/sys_belief_m.py', tau_per_fold=tz['tau_per_fold'],
                       note='weight = 1/4 per future (format of SYS); mass_norm = group mass / sum over the four listed futures (display)',
                       items=lg), open(f, 'w'), indent=0)


def pictures(Rk):
    """schematic state pictures (code/sys_schematic.py samples_one, unchanged; as sys/t0/run_schematic_a0.sh made SYS_A0) for the
    24 demo recordings at +0/+2, futures 2-4; future 1 = symlink to the SYS_A0 sample-0 picture. One process (no Pool)."""
    import sys_schematic as S
    dev = dev_list(); demo = [dev[i] for i in range(0, 120, 5)]
    t0 = time.time(); nw = nl = 0; miss = []
    for k in (0, 2):
        for s in demo:
            item = Rk[k][s]['item']
            rf = S.readout_frames()[s]
            rel = Path('p%d' % k) / 's0' / s.replace('/', '__') / rf['camera'] / ('%05d.png' % int(rf['t_return']))
            src, dst = Path(ST) / 'SYS_A0' / rel, Path(ST) / 'SYSM_A0' / rel
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True); os.symlink(src, dst); nl += 1
            elif not src.exists():
                miss.append(str(src))
            _, w_, _ = S.samples_one((DIRS['SYS-M'] + '/p%d/%s_K4.npz' % (k, item), item, ST, 'SYSM_A0', k))
            nw += w_
    return dict(demo_recordings=len(demo), points=[0, 2], drawn=nw, s0_links=nl, s0_missing=miss, seconds=round(time.time() - t0, 1))


def demo_json(Rk):
    dev = dev_list(); out = []
    for i in (0, 30, 60, 90):
        s = dev[i]
        for k in (0, 2):
            r = Rk[k][s]; objs = np.array(r['objs'])
            z = np.load(DIRS['SYS-M'] + '/p%d/%s_K4.npz' % (k, r['item']))
            ys = r['y'][r['sel']]
            fut = []
            for j, m in enumerate(z['member_index']):
                mv = r['M'][m]
                fut.append(dict(future=j + 1, member_index=int(m), moved_object_ids=objs[mv].tolist(), mass_norm=round(float(z['mass_norm'][j]), 4),
                                equals_truth=bool((mv[r['sel']] == ys).all())))
            out.append(dict(dev_index=i, scene=s, item=r['item'], point=k, futures=fut, any_future_equals_truth=any(f['equals_truth'] for f in fut),
                            seen_moving_object_ids=objs[r['vis']].tolist()))
    return dict(source='code/sys_belief_m.py; sys/belief3/SYSM (decision C29: SYS-M = S6 of PR8)', written=time.strftime('%F %T'),
                note='moved-vector over the recording\'s scored pins; equals_truth on the scored pin set (1,007 set; caption only, truth '
                     'is not used to choose futures); mass_norm = group mass / sum over the four futures',
                items=out)


def main():
    dry = '--dry' in sys.argv
    for p in (T_OUT, J_OUT) + tuple(DIRS.values()) + (ST + '/SYSM_A0',):
        if os.path.exists(p) and not dry:
            sys.exit('refusing to overwrite ' + p)
    t0 = time.time()
    Rk, M, CHK = {}, {}, []
    for k in POINTS:
        Rk[k] = run_point(k)
        M[k] = metrics(Rk[k])
        CHK += golden(Rk[k], M[k][1], M[k][2], k)
        print('+%d computed %.0fs' % (k, time.time() - t0), flush=True)
    for c in CHK:
        print('GOLDEN', c[0], c[1], 'pass' if c[2] else 'FAIL', flush=True)
    if not all(c[2] for c in CHK):
        sys.exit('golden check failed: nothing written')
    lines = ['point,kind,row,metric,value,lo,hi,n_rec']
    conds = ['point,c1_covK4_SYSM_minus_NAIVE,c1_lo,c1_hi,c1_ci_lo_above_0,c2_dprime_SYSM,c2_dprime_SYS,c2_diff,c2_not_below_by_more_than_0.15,'
             'c3_F_SYSM,c3_F_SYS,c3_diff,c3_not_above_by_more_than_0.03,n_conditions_met']
    PT = {}
    for k in POINTS:
        PT[k] = table(k, *M[k], lines, conds)
    extra = []
    for k in POINTS:
        for c in ('SYS-M', 'SYSMW'):
            extra.append('%d,%s,fewer_than_4_distinct_moved_vectors_recordings,%d' % (k, c, sum(int(R['fill'][(c, 4)]) for R in Rk[k].values())))
        extra.append('%d,SYS-M,recordings_without_valid_group,%d' % (k, sum(int(R['noval']) for R in Rk[k].values())))
    text = ('# SYS-M futures (decision C29, C30; code/sys_belief_m.py = S6 of code/pr8_sampler.py). TRAIN dev, 126 recordings; scored on the '
            '1,007 pin set; K = 4 unless named; bootstrap over recordings 10,000 default_rng(0), one index matrix per point; '
            'kind=diff rows are paired differences. EXPLORATORY on dev (C30 d).\n' + '\n'.join(lines)
            + '\n\n# Futures claim, C29 (2) conditions per point (values; no verdict here): (1) K = 4 joint coverage SYS-M minus NAIVE, '
            'paired 95% CI lower end > 0; (2) SYS-M d\' over its four futures >= SYS d\' - 0.15 (point); (3) SYS-M F <= SYS F + .03 (point). '
            'Rule: at +0 and +2 (+8 shown beside).\n' + '\n'.join(conds)
            + '\n\n# checks\n' + '\n'.join('%s,%s' % (c[0], c[1]) for c in CHK) + '\n' + '\n'.join(extra) + '\n')
    if dry:
        open('/tmp/claude-115815/s/063536345239/scratchpad/sys_futures_dry.csv', 'w').write(text)
        print(text); return
    for k in POINTS:
        write_npz(k, Rk[k])
    with open(T_OUT, 'x') as fh:
        fh.write(text)
    with open(J_OUT, 'x') as fh:
        json.dump(demo_json(Rk), fh, indent=1)
    with open(OO + '/logs/method_variants.jsonl', 'a') as fh:
        for c, nm in (('SYS-M', 'SYSM'), ('SYSMW', 'SYSMW')):
            d = dict(time=time.strftime('%F %T'), method=nm, row=c, teacher='A0', points=list(POINTS), source='code/sys_belief_m.py',
                     rule='S6 of PR8 (C29)' if c == 'SYS-M' else 'S6W of V11 (weight-only mass; C29 ablation)', exploratory=True)
            for k in POINTS:
                P = PT[k][0]
                d['p%d_cov_K4' % k] = [round(x, 4) for x in P[(c, 'cov_K4')]]
                d['p%d_near_K4' % k] = round(P[(c, 'near_K4')][0], 4)
                d['p%d_H_F_dprime_fut1to4' % k] = [round(P[(c, m)][0], 4) for m in ('H_fut1to4', 'F_fut1to4', 'dprime_fut1to4')]
                d['p%d_distinct_K4' % k] = round(P[(c, 'distinct_K4')][0], 4)
                if c == 'SYS-M':
                    d['p%d_C29_conditions_cov_dprime_F' % k] = [bool(x) for x in PT[k][1]]
            fh.write(json.dumps(d) + '\n')
    print(text, flush=True)
    print('PICTURES', json.dumps(pictures(Rk)), flush=True)
    print('done %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
