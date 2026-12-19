"""P1.5c (MASTER PLAN addendum A1): sensitivity of the F2 numbers to the outcome rule.
moved = displacement > D or tilt > T (from the registered t_turn pose to t_return), fell = tilt > T,
for D in {1, 2, 4} cm and T in {30, 45, 60} degrees (registered rule: D = 2 cm, T = 45 deg).
Rows: A0 and STEPB2M (their 1000 members, weights), FROZEN (every object at its last valid seen pose; the registered FROZEN row).
Per row: p = weighted share of members with the event; per-recording mean Brier over +8 survivors (split 'undecided');
paired FROZEN - A0 and FROZEN - STEPB2M, bootstrap over recordings (10,000, default_rng(0) via the harness).
  python sensitivity_outcome.py [--point 8]  -> tables/sensitivity_outcome_p<k>.csv
Golden check: at D = 2 cm, T = 45 deg the A0 and FROZEN survivor Brier means must equal the scored rows (pins_p<k>.json).
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import egb as E          # noqa: E402
H = E.H
OO = E.OO


def disp_tilt(Pt, Qt, P, Q):
    _, d, t = H.outcome(Pt[None], Qt[None], P, Q)
    return np.asarray(d, float), np.asarray(t, float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--point', type=int, default=8)
    a = ap.parse_args()
    p = a.point
    its = E.items_for(p)
    F = json.load(open(OO + '/T2/egb/features_A0_p%d.json' % p))
    rows = F['rows']
    data = {}                                         # (scene, object) -> dict(real (d,t), A0 (d,t,w), STEPB2M (d,t,w), FROZEN (d,t))
    for s in sorted(its):
        it = its[s]
        g = dict(np.load(it['seen'])); truth = dict(np.load(it['sealed']))
        fc = {m: np.load(it[m]) for m in ('A0', 'STEPB2M')}
        Pt, Qt = truth['turn_position'], truth['turn_quaternion']
        for r in [r for r in rows if r['scene'] == s]:
            k = r['col']
            rd, rt = disp_tilt(Pt[k], Qt[k], truth['return_position'][k][None], truth['return_quaternion'][k][None])
            ent = dict(split=r['s'], real=(rd[0], rt[0]))
            for m, f in fc.items():
                w = np.asarray(f['weight'], float); w = w / w.sum()
                d_, t_ = disp_tilt(Pt[k], Qt[k], np.asarray(f['position'], float)[:, k], np.asarray(f['quaternion'], float)[:, k])
                ent[m] = (d_, t_, w)
            pl, ql = E.last_valid(g, k)
            if pl is None:
                pl, ql = Pt[k], Qt[k]
            fd, ft = disp_tilt(Pt[k], Qt[k], pl[None], ql[None])
            ent['FROZEN'] = (fd, ft, np.ones(1))
            data[(s, r['object'])] = ent
    pins = json.load(open(OO + '/T2/scores/pins_p%d.json' % p))['pins']
    out = ['point,disp_cm,tilt_deg,target,subset,row_a,row_b,real_rate,mean_a,mean_b,diff,ci_lo,ci_hi,n_rec,n_pins,source']
    for D in (0.01, 0.02, 0.04):
        for T in (30.0, 45.0, 60.0):
            br = {m: {} for m in ('A0', 'STEPB2M', 'FROZEN')}
            real = {'moved': [], 'fell': []}
            for (s, o), e in data.items():
                if e['split'] != 'survivor':
                    continue
                yd, yt = e['real']
                ym, yf = float(yd > D or yt > T), float(yt > T)
                real['moved'].append(ym); real['fell'].append(yf)
                for m in br:
                    d_, t_, w = e[m]
                    pm, pf = float(w @ ((d_ > D) | (t_ > T))), float(w @ (t_ > T))
                    br[m].setdefault(s, []).append(((pm - ym) ** 2, (pf - yf) ** 2))
            for j, tgt in enumerate(('moved', 'fell')):
                per = {m: {s: float(np.mean([x[j] for x in v])) for s, v in br[m].items()} for m in br}
                for a_, b_ in (('FROZEN', 'A0'), ('FROZEN', 'STEPB2M')):
                    S = sorted(per[a_])
                    dvec = np.array([per[a_][s] - per[b_][s] for s in S])
                    bs = H.boot(dvec)
                    out.append('%d,%g,%g,%s,survivors,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d,oov2/T2/egb/features_A0_p%d.json + forecasts' % (
                        p, D * 100, T, tgt, a_, b_, np.mean(real[tgt]), np.mean([per[a_][s] for s in S]), np.mean([per[b_][s] for s in S]),
                        dvec.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(S), len(real[tgt]), p))
                if D == 0.02 and T == 45.0:                   # golden check against the scored rows
                    for m in ('A0', 'FROZEN'):
                        key = 'brier' if tgt == 'moved' else 'brier_fell'
                        sc = {}
                        for x in pins:
                            if x['method'] == m and x['split'] == 'undecided':
                                sc.setdefault(x['scene'], []).append(x[key])
                        ref = np.mean([np.mean(v) for v in sc.values()]); mine = np.mean(list(per[m].values()))
                        print('golden', m, tgt, 'scored %.5f recomputed %.5f' % (ref, mine))
                        assert abs(ref - mine) < 2e-3, (m, tgt, ref, mine)
    open(OO + '/tables/sensitivity_outcome_p%d.csv' % p, 'w').write('\n'.join(out) + '\n')
    print('\n'.join(l for l in out if ',FROZEN,A0,' in l or l.startswith('point')))


if __name__ == '__main__':
    main()
