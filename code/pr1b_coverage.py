"""PR1b coverage probe (task card cards/PR1b_probe_coverage.md; decision.md C22). PROBE, exploratory, TRAIN dev only, CPU only,
single process. Reads stored files only (Q1, Q2); Q3 re-runs the A0 filter (deterministic, seed 0) on 12 recordings at +0 and rolls
out at most 50 members per recording. Writes tables/pr1b_coverage.csv (Q1, Q2) and tables/pr1b_coverage_q3.csv (Q3) + stdout.
  Q1 coverage at K of the true moved-vector by K members drawn by
     (a) SYS generalised: mismatch to the stored decision vector d over the sampler's scored pins; if >= K members are at the
         minimum, systematic draw of K among them by A0 weight (seed 0, rng [0, crc32(item)], u = (U + arange(K)) / K;
         zero weight -> uniform), exactly the stored sys4 recipe at K = 4; if fewer than K are at the minimum, all of them,
         then the next mismatch levels, each in descending A0 weight order (distinct members; K = 1000 -> all members)
     (b) NAIVE: the same systematic draw on all 1000 members by raw A0 weight (stored sys/naive recipe at K = 4)
     (c) UNIFORM: first K of a permutation of the 1000 members, rng default_rng([0, crc32(item)]) (no replacement, nested in K)
     coverage = some drawn member has zero mismatch to the truth on the recording's pins of the 1,007 set; also mean minimum
     mismatch. Secondary pin set: all 1,008 scored pins (PR1's coverage convention).
  Q2 VIDEO rows, read-out v2 per-sample calls: one-clip joint accuracy (seed 0; mean over seeds 0-2), best-of-3 coverage,
     REAL frames (read-out v2) joint accuracy; state-level K = 3 coverage: stored samples 0-2 (C17 convention) and Q1 samplers at K = 3.
  Bootstrap: recordings, 10,000, default_rng(0), one index matrix per point shared by every row and every paired difference.
    PYTHONPATH=$B/deps/code/rfr-v2-stage0 $B/env/rfr/bin/python pr1b_coverage.py [q12|q3|q3time]
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E                      # noqa: E402
import cmr as C                      # noqa: E402
import sys_belief as SB              # noqa: E402
import sys_belief2 as S2             # noqa: E402

OO = E.OO
POINTS = (0, 2)
KS = (1, 2, 3, 4, 8, 16, 64, 256, 1000)
BOOT = 10000


def sysK(w, seed, item, K):
    rng = np.random.default_rng([seed, zlib.crc32(item.encode())])
    u = (rng.uniform() + np.arange(K)) / K
    return np.minimum(np.searchsorted(np.cumsum(w / w.sum()), u), len(w) - 1)


def draw_a(mis_d, w, item, K, stored_rule=False):
    mn = int(mis_d.min()); at = np.where(mis_d == mn)[0]
    if stored_rule or len(at) >= K:
        ww = np.ones(len(at)) if w[at].sum() <= 0 else w[at]
        return at[sysK(ww, SB.SEED, item, K)]
    order = np.lexsort((-w, mis_d))            # mismatch level first, then descending weight
    return order[:K]


def draw_b(w, item, K):
    return sysK(w, SB.SEED, item, K)


def draw_c(n, item, K):
    return np.random.default_rng([0, zlib.crc32(item.encode())]).permutation(n)[:K]


def ci(v):
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def load_video(k):
    def per(files):
        out = {}
        for f in files:
            d = json.load(open(OO + '/' + f % k))
            for x, v in d['per_sample'].items():
                q = (x.rsplit('|', 1)[0], int(x.rsplit('|', 1)[1]))
                assert q not in out
                out[q] = [int(a) for a in v]
        return out
    V = {'BASE': per(['T3r2/video_s012_p%d.json']), 'LORA_D': per(['T3r2/lora_full_f%d_p%%d.json' % K for K in range(5)]),
         'FROZEN_VIDEO': per(['T3r2/base2_FROZEN_p%d.json'])}
    R = json.load(open(OO + '/T3/readout2_real.json'))['pins']
    V['REAL'] = {(s, int(o)): [int(bool(v['moved']))] for s, dd in R.items() for o, v in dd.items() if v.get('moved') is not None}
    rtruth = {(s, int(o)): v.get('truth') for s, dd in R.items() for o, v in dd.items()}
    return V, rtruth


def q12():
    out = ['# PR1b coverage (PROBE, exploratory; code/pr1b_coverage.py). pins: v1007 = the 1,007 set, all = 1,008 scored pins',
           'section,point,pins,method,K,n_rec,coverage,cov_lo,cov_hi,mean_min_mismatch,mm_lo,mm_hi']
    diffs = ['section,point,pins,diff,K,d_coverage,lo,hi,d_mean_min_mismatch,lo,hi']
    q2 = ['section,point,row,quantity,n_rec,value,lo,hi']
    extra = ['section,point,item,value']
    summ = {}
    for k in POINTS:
        its = E.items_for(k)
        rows = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % k))['rows']
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins']
        fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
        vset = S2.video_set(k)
        V, rtruth = load_video(k)
        recs = sorted(its)
        COV = {}   # (pins, method, K) -> per-rec min mismatch
        g_sys = g_nai = 0; n_fill_diff4 = 0; n_lt = {}
        VJ = {}    # (row, quantity) -> per-rec value
        vkeys = set(fr)
        for r_ in V.values():
            vkeys &= set(r_)
        assert vkeys == vset, (len(vkeys), len(vset))
        rt_bad = sum(int(rtruth[q] is not None and int(rtruth[q]) != int(fr[q]['outcome'])) for q in vkeys)
        extra.append('q2,%d,real_readout_truth_disagrees_with_FROZEN_outcome_pins,%d' % (k, rt_bad))
        extra.append('q2,%d,common_v2_pin_set_size,%d' % (k, len(vkeys)))
        for s in recs:
            it = its[s]; item = it['item']
            rs = [r for r in rows if r['scene'] == s]
            objs = [int(r['object']) for r in rs]
            y = np.array([int(r['y']) for r in rs]).astype(bool)
            for r in rs:
                assert float(r['y']) == float(fr[(s, int(r['object']))]['outcome'])
            sel = np.array([(s, o) in vset for o in objs])
            d0 = C.prep_item(it, rs, 'A0')
            N0 = len(d0['w']); M = d0['A'][:N0, :len(rs)] > 0.5; w = d0['w']
            z = np.load(OO + '/sys/belief3/SYS/p%d/%s_K4.npz' % (k, item))
            zn = np.load(OO + '/sys/naive/p%d/%s_K4.npz' % (k, item))
            assert [int(o) for o in z['objects']] == objs
            mis_d = (M != np.asarray(z['d']).astype(bool)[None]).sum(1)
            g_sys += int(np.array_equal(draw_a(mis_d, w, item, 4, stored_rule=True), z['member_index']))
            g_nai += int(np.array_equal(draw_b(w, item, 4), zn['member_index']))
            n_fill_diff4 += int(not np.array_equal(draw_a(mis_d, w, item, 4), z['member_index']))
            nat = int((mis_d == mis_d.min()).sum())
            for K in KS:
                n_lt[K] = n_lt.get(K, 0) + int(nat < K)
            mt = {'v1007': (M[:, sel] != y[sel][None]).sum(1), 'all': (M != y[None]).sum(1)}
            draws = {}
            for K in KS:
                draws[('a', K)] = draw_a(mis_d, w, item, K)
                draws[('b', K)] = draw_b(w, item, K)
                draws[('c', K)] = draw_c(N0, item, K)
            draws[('a_stored_s012', 3)] = np.asarray(z['member_index'])[:3]
            draws[('b_stored_s012', 3)] = np.asarray(zn['member_index'])[:3]
            draws[('a_stored_s0', 1)] = np.asarray(z['member_index'])[:1]
            draws[('b_stored_s0', 1)] = np.asarray(zn['member_index'])[:1]
            draws[('all_members', 1000)] = np.arange(N0)
            for (m, K), idx in draws.items():
                for pn, mv in mt.items():
                    COV.setdefault((pn, m, K), []).append(int(mv[idx].min()))
            # Q2 video rows on the same 1,007 pins
            ks = [(s, o) for o in objs if (s, o) in vset]
            yt = np.array([int(fr[q]['outcome']) for q in ks])
            for row, Vr in V.items():
                C_ = np.array([Vr[q] for q in ks])          # (pins, samples)
                ok = (C_ == yt[:, None]).all(0)             # per sample: whole recording right
                VJ.setdefault((row, 'joint_acc_sample0'), []).append(float(ok[0]))
                VJ.setdefault((row, 'joint_acc_mean_over_samples'), []).append(float(ok.mean()))
                VJ.setdefault((row, 'n_samples'), []).append(float(len(ok)))
                if len(ok) >= 3:
                    VJ.setdefault((row, 'best_of_3_coverage'), []).append(float(ok[:3].any()))
                    VJ.setdefault((row, 'mean_min_mismatch_3'), []).append(float((C_[:, :3] != yt[:, None]).sum(0).min()))
                VJ.setdefault((row, 'mean_mismatch_sample0'), []).append(float((C_[:, 0] != yt).sum()))
        print('+%d GOLDEN sampler(a) stored rule K4 = stored SYS member_index: %d/126; sampler(b) K4 = stored naive: %d/126; '
              'fill rule differs from stored at K4 in %d recordings' % (k, g_sys, g_nai, n_fill_diff4), flush=True)
        extra += ['golden,%d,sys_stored_rule_K4_equal_recordings,%d' % (k, g_sys), 'golden,%d,naive_K4_equal_recordings,%d' % (k, g_nai),
                  'golden,%d,fill_rule_K4_differs_recordings,%d' % (k, n_fill_diff4)]
        extra += ['q1,%d,n_rec_fewer_than_K_at_min_K%d,%d' % (k, K, n_lt[K]) for K in KS]
        bidx = np.random.default_rng(0).integers(0, len(recs), size=(BOOT, len(recs)))
        for (pn, m, K), v in COV.items():
            v = np.array(v); c = (v == 0).astype(float)
            cl, ch = ci(c[bidx].mean(1)); ml, mh = ci(v[bidx].mean(1))
            out.append('q1,%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f' % (k, pn, m, K, len(v), c.mean(), cl, ch, v.mean(), ml, mh))
            summ[(k, pn, m, K)] = (c.mean(), cl, ch, v.mean())
        for pn in ('v1007', 'all'):
            for K in KS:
                for a_, b_ in (('a', 'b'), ('a', 'c'), ('b', 'c')):
                    va, vb = np.array(COV[(pn, a_, K)]), np.array(COV[(pn, b_, K)])
                    dc = (va == 0).astype(float) - (vb == 0); dm = va - vb.astype(float)
                    l1, h1 = ci(dc[bidx].mean(1)); l2, h2 = ci(dm[bidx].mean(1))
                    diffs.append('q1diff,%d,%s,%s-%s,%d,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f,%+.4f' % (k, pn, a_, b_, K, dc.mean(), l1, h1, dm.mean(), l2, h2))
                    summ[(k, pn, a_ + '-' + b_, K)] = (dc.mean(), l1, h1)
        for (row, qn), v in VJ.items():
            v = np.array(v); l_, h_ = ci(v[bidx].mean(1))
            q2.append('q2,%d,%s,%s,%d,%.4f,%.4f,%.4f' % (k, row, qn, len(v), v.mean(), l_, h_))
            summ[(k, 'video', row, qn)] = (v.mean(), l_, h_)
    open(OO + '/tables/pr1b_coverage.csv', 'w').write('\n'.join(out) + '\n\n' + '\n'.join(diffs) + '\n\n' + '\n'.join(q2) + '\n\n' + '\n'.join(extra) + '\n')
    print('\n'.join(out)); print('\n'.join(diffs)); print('\n'.join(q2)); print('\n'.join(extra))
    json.dump({'|'.join(map(str, kk)): vv for kk, vv in summ.items()}, open('/tmp/claude-115815/s/063536345239/scratchpad/pr1b_summ.json', 'w'))


def joint_stats(Mv, und, idx, w):
    """entropy (bits) of the joint moved-vector and mean per-object variance of moved over objects not seen moving,
    members idx weighted by their A0 weights (renormalised within the subset)"""
    ww = w[idx] / w[idx].sum()
    rows = {}
    for m, x in zip(idx, ww):
        key = Mv[m].tobytes(); rows[key] = rows.get(key, 0.0) + x
    p = np.array(list(rows.values())); ent = float(-(p * np.log2(np.where(p > 0, p, 1))).sum())
    if und.any():
        q = (ww[:, None] * Mv[idx][:, und]).sum(0); var = float((q * (1 - q)).mean())
    else:
        var = np.nan
    return ent, var, len(rows)


def q3(point=0, n_mem=50, nrec=12, time_only=False):
    import sys_replay as R
    import pybullet as pb
    R.set_teacher('A0', point)
    its = E.items_for(point)
    dev = sorted(json.load(open(OO + '/T3/readout_real.json'))['frames'])
    scenes = [dev[i] for i in range(0, 120, 10)][:nrec]
    rows = json.load(open(OO + '/sys/belief3/features_A0_p%d.json' % point))['rows']
    P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
    fr = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'FROZEN'}
    vset = S2.video_set(point)
    lines = ['# PR1b Q3 (PROBE): outcome variation among members with nearly the same ball state; +%d, %d recordings (dev[0:120:10]); '
             'A0 filter re-run (seed 0), %d members per recording rolled out (uniform draw w/o replacement, rng [0, crc32(item)])' % (point, len(scenes), n_mem),
             'scene,n_pins,n_undecided,check_max_assim_weight_diff,check_max_end_pos_diff_m,check_max_end_angle_deg,seconds,'
             'ent_all1000,var_all1000,ent_50,var_50,ent_turn5,var_turn5,ndist_turn5,ent_rand5,var_rand5,'
             'ent_cause100,var_cause100,ent_rand100,var_rand100,turn5_mu_sd_over_50_mu_sd,turn5_e_sd_over_50_e_sd']
    res = []
    for s in scenes:
        t0 = time.time()
        it = its[s]; item = it['item']
        a = R.run_args(it, 'A0', point)
        g = dict(np.load(it['seen'], allow_pickle=True)); g['scene'] = ''
        res_, why = R.FC.from_seen(g, pin_radius='belly90', ball_radius='const')
        assert res_ is not None, why
        scene, obs = res_
        cols = [b['column'] for b in scene['bodies']]
        times, t_ret = R.FC._times(g, None)
        sigma = R.FC._sigma(g, None, len(cols), cols)
        F = R.FC.TimedFilter()
        ens = F.assimilate_t(scene, obs, times, sigma, N=1000, seed=0, proposal=None, vhat='two')
        stored = np.load(it['A0'])
        wdiff = float(np.abs(ens['w'] - stored['weight']).max())
        t_as = time.time() - t0
        frames = np.asarray(g['frames']); ret_frame = int(g['t_return_frame'])
        after = np.arange(frames[-1] + 1, ret_frame + 1)
        t_after = times[-1] + (after - frames[-1]) * ((t_ret - times[-1]) / max(ret_frame - frames[-1], 1))
        ft = np.concatenate([times, t_after])
        members = draw_c(1000, item, n_mem)
        want = set(int(m) for m in members)
        # forecast_t stream (sys_replay.forecast_members), every member's draws consumed in order; turn state captured
        rng = np.random.default_rng(0 + 1)
        scene0 = ens['scene0']; K = len(scene0['bodies'])
        movable = [kk for kk, b in enumerate(scene0['bodies']) if b['role'] != 'static']
        mover = [kk for kk, b in enumerate(scene0['bodies']) if b['role'] == 'mover'][0]
        t_turn = float(times[-1]); P_ = R.B.PRIOR
        cause, turn, endP, endQ = {}, {}, {}, {}
        for i, u in enumerate(ens['U']):
            c = R.Fm.u_to_causes(u, K, ens['v_hat'])
            dmu, de = rng.normal(0, 0.1 * 4.0, 2)
            sj = np.broadcast_to(np.asarray(sigma, float), (len(times), K)).mean(0)
            jit = rng.normal(0, 1, (K, 3)) * (4.0 * sj)[:, None]; jit[:, 2] = 0
            mu = float(np.clip(c['mu'] + dmu, *P_['mu'])); e = float(np.clip(c['e'] + de, *P_['e']))
            cause[i] = np.r_[c['dx'], c['dy'], c['v0'][:2], jit[mover, :2], mu, e, c['rolling']]
            if i not in want:
                continue
            cap = {}

            def apply(ids, c=c, mu=mu, e=e, jit=jit, cap=cap):            # sys_replay.forecast_members' apply + capture
                if R.B.SPLIT_FIXED is None:
                    pb.changeDynamics(0, -1, lateralFriction=mu, restitution=e, physicsClientId=F.w.cid)
                for kk, uid in enumerate(ids):
                    if R.B.SPLIT_FIXED is None:
                        pb.changeDynamics(uid, -1, lateralFriction=mu, restitution=e, physicsClientId=F.w.cid)
                    if kk in movable:
                        p_, q_ = pb.getBasePositionAndOrientation(uid, physicsClientId=F.w.cid)
                        v_, w_ = pb.getBaseVelocity(uid, physicsClientId=F.w.cid)
                        pb.resetBasePositionAndOrientation(uid, (np.array(p_) + jit[kk]).tolist(), q_, physicsClientId=F.w.cid)
                        pb.resetBaseVelocity(uid, v_, w_, physicsClientId=F.w.cid)
                        if kk == mover:
                            cap['x'] = np.r_[np.array(p_) + jit[kk], v_, w_]
            Pm, Qm = F._run(scene0, c, ft, switch=(t_turn, apply))
            turn[i] = cap['x']
            pw, qw = R.FC.to_contract(scene, Pm[None], Qm[None])
            endP[i], endQ[i] = pw[0, -1], qw[0, -1]
        # check: replayed end states equal the stored A0 member end states
        dpos = dang = 0.0
        for i in members:
            for j, cc in enumerate(cols):
                sp, sq = stored['position'][i, cc], stored['quaternion'][i, cc]
                if np.isfinite(sp).all():
                    dpos = max(dpos, float(np.linalg.norm(endP[i][j] - sp))); dang = max(dang, float(R.qangle(endQ[i][j], sq)))
        if time_only:
            print('timing %s: assimilation %.1fs, total %.1fs, wdiff %.1e, dpos %.2e m, dang %.2e deg' % (s, t_as, time.time() - t0, wdiff, dpos, dang), flush=True)
            return
        rs = [r for r in rows if r['scene'] == s]
        objs = [int(r['object']) for r in rs]
        d0 = C.prep_item(it, rs, 'A0'); N0 = len(d0['w']); w = d0['w']
        sel = np.array([(s, o) in vset for o in objs])
        Mv = (d0['A'][:N0, :len(rs)] > 0.5)[:, sel]
        und = np.array([fr[(s, o)]['split'] == 'undecided' for o in objs])[sel]
        allm = np.arange(N0)
        e1000, v1000, _ = joint_stats(Mv, und, allm, w)
        e50, v50, _ = joint_stats(Mv, und, members, w)
        X = np.array([turn[i][:6] for i in members])            # ball position (after the turn jitter) and linear velocity at t_turn
        wm = w[members] / w[members].sum()
        mu_ = (wm[:, None] * X).sum(0); sd = np.sqrt((wm[:, None] * (X - mu_) ** 2).sum(0)); sd[sd < 1e-9] = 1
        dist = np.linalg.norm((X - mu_) / sd, axis=1)
        nsel = max(1, int(round(0.1 * n_mem)))
        near = members[np.argsort(dist)[:nsel]]
        e5, v5, nd5 = joint_stats(Mv, und, near, w)
        rr = np.random.default_rng(0)
        rnd = [joint_stats(Mv, und, rr.choice(members, nsel, replace=False), w)[:2] for _ in range(1000)]
        er5, vr5 = float(np.mean([x[0] for x in rnd])), float(np.nanmean([x[1] for x in rnd]))
        Xc = np.array([cause[i][:6] for i in allm])             # ball start offset, start velocity, ball jitter at the turn
        mc = (w[:, None] * Xc).sum(0); sc = np.sqrt((w[:, None] * (Xc - mc) ** 2).sum(0)); sc[sc < 1e-9] = 1
        dc = np.linalg.norm((Xc - mc) / sc, axis=1)
        near100 = np.argsort(dc)[:100]
        e100, v100, _ = joint_stats(Mv, und, near100, w)
        rnd = [joint_stats(Mv, und, rr.choice(N0, 100, replace=False), w)[:2] for _ in range(200)]
        er100, vr100 = float(np.mean([x[0] for x in rnd])), float(np.nanmean([x[1] for x in rnd]))
        pm = np.array([cause[i][6:8] for i in members]); pn = np.array([cause[i][6:8] for i in near])
        sr = pn.std(0) / np.maximum(pm.std(0), 1e-12)
        r_ = [s, int(sel.sum()), int(und.sum()), wdiff, dpos, dang, time.time() - t0, e1000, v1000, e50, v50, e5, v5, nd5, er5, vr5,
              e100, v100, er100, vr100, sr[0], sr[1]]
        res.append(r_)
        lines.append(','.join(x if isinstance(x, str) else ('%d' % x if isinstance(x, (int, np.integer)) else '%.4g' % x) for x in r_))
        print(lines[-1], flush=True)
    A = np.array([r_[7:] for r_ in res], float)
    names = lines[1].split(',')[7:]
    lines.append('MEAN,' + ',' * 6 + ','.join('%.4f' % x for x in np.nanmean(A, 0)))
    lines.append('# columns after seconds: ' + ' '.join(names))
    lines.append('# n recordings with ent_turn5 > 0: %d / %d; with ent_cause100 > 0: %d / %d' % (
        int((A[:, names.index('ent_turn5')] > 0).sum()), len(A), int((A[:, names.index('ent_cause100')] > 0).sum()), len(A)))
    open(OO + '/tables/pr1b_coverage_q3.csv', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines[-3:]))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'q12'
    if what == 'q12':
        q12()
    elif what == 'q3time':
        q3(time_only=True)
    elif what == 'q3':
        q3()
