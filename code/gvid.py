"""METHOD_RULES.md M3 (GVID, belief-gated video continuation; rule written 2026-12-09 22:15 ET before any gated clip existed).
Compares GVID (seeds 0, 1) with VIDEO-S01 (the plain VACE-1.3B row, seeds 0, 1) on the same pins through the same read-out.
Moved only. Per-recording mean pin Brier; paired bootstrap over recordings (harness.boot, 10,000, default_rng(0)).
  G1 +8 survivors: CI of GVID - VIDEO-S01 entirely below -0.02 (WEAK: below 0)
  G2 +8 movers: mean difference <= +0.01
  G3 +0 all pins: not worse by more than 0.01 (one-sided bootstrap p of H0 diff >= +0.01 below 0.05)
  G4 +8 all pins: CI entirely below 0
Secondary: per seed; against the read-out on the real frames (same pins); share of FIXED pins read "stayed".
  python gvid.py [--quick]   -> tables/gvid.csv, T2/scores/decision_m3.json (only when all four inputs exist)
--quick: login-node test on fabricated inputs in a scratch dir (checks the arithmetic and the verdict logic)."""
import json, os, sys, glob
import numpy as np
sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/rfr-v2-stage0')
from v3 import harness as H  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'


def per_rec(V, truth, sel):
    d = {}
    for key, p in V.items():
        s, k = key.rsplit('|', 1)
        t = truth.get((s, int(k)))
        if t is None or (sel and t['split'] != sel):
            continue
        d.setdefault(s, []).append((p - t['outcome']) ** 2)
    return {s: float(np.mean(v)) for s, v in d.items()}


def paired(a, b):
    S = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in S])
    bs = H.boot(d)
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n_rec=len(S),
                p_noninf=float((1 + np.sum(bs >= 0.01)) / (1 + len(bs))))


def common(G, V):
    k = sorted(set(G) & set(V))
    return {x: G[x] for x in k}, {x: V[x] for x in k}


def decide(G8, V8, G0, V0, truth8, truth0):
    G8, V8 = common(G8, V8); G0, V0 = common(G0, V0)
    g1 = paired(per_rec(G8, truth8, 'undecided'), per_rec(V8, truth8, 'undecided'))
    g2 = paired(per_rec(G8, truth8, 'visible'), per_rec(V8, truth8, 'visible'))
    g3 = paired(per_rec(G0, truth0, None), per_rec(V0, truth0, None))
    g4 = paired(per_rec(G8, truth8, None), per_rec(V8, truth8, None))
    ok = dict(G1=g1['hi'] < -0.02, G1_weak=g1['hi'] < 0, G2=g2['mean'] <= 0.01, G3=g3['p_noninf'] < 0.05, G4=g4['hi'] < 0)
    if ok['G1'] and ok['G2'] and ok['G3'] and ok['G4']:
        v = 'GO'
    elif ok['G1_weak'] and ok['G2'] and ok['G3'] and ok['G4']:
        v = 'WEAK-GO'
    else:
        v = 'NO-GO'
    return dict(verdict=v, G1_p8_survivors=g1, G2_p8_movers=g2, G3_p0_all=g3, G4_p8_all=g4, ok=ok, n_pins_p8=len(G8), n_pins_p0=len(G0))


def main(base):
    need = {k: base + '/T3/%s.json' % k for k in ('gvid_p8', 'gvid_p0', 'video_s01_p8', 'video_s01_p0')}
    miss = [k for k, f in need.items() if not os.path.exists(f)]
    if miss:
        print('GVID not scored: missing', miss); return None
    J = {k: json.load(open(f)) for k, f in need.items()}
    truth = {}
    for p in (0, 8):
        truth[p] = {(o['scene'], o['object']): o for o in json.load(open(base + '/T2/scores/pins_p%d.json' % p))['pins'] if o['method'] == 'FROZEN'}
    D = decide(J['gvid_p8']['p'], J['video_s01_p8']['p'], J['gvid_p0']['p'], J['video_s01_p0']['p'], truth[8], truth[0])
    D.update(rule='METHOD_RULES.md M3 (written 2026-12-09 22:15 ET)', seeds=[0, 1], variants_tried=1,
             note='FIXED pins are kept at the last look frame, so the read-out reads them "stayed" almost by construction: GVID renders the belief.')
    # secondary: against the read-out on the real frames, and the read-out of FIXED pins
    R = json.load(open(base + '/T3/readout_real.json'))['pins']
    rows = ['point,split,row,n_pins,n_rec,mean_p,brier_moved,real_rate,realframe_call_rate,source']
    for p in (0, 8):
        for split, sel in (('all', None), ('survivors', 'undecided'), ('movers', 'visible')):
            for name in ('gvid', 'video_s01'):
                V = J['%s_p%d' % (name, p)]['p']
                Vc = {k: V[k] for k in set(J['gvid_p%d' % p]['p']) & set(J['video_s01_p%d' % p]['p'])}
                pr = per_rec(Vc, truth[p], sel)
                ks = [k for k in Vc if (truth[p].get((k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1]))) or {}).get('split') == sel or sel is None]
                rf = [float(R[k.rsplit('|', 1)[0]][k.rsplit('|', 1)[1]]['moved']) for k in ks if k.rsplit('|', 1)[1] in R.get(k.rsplit('|', 1)[0], {})]
                rows.append('%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,oov2/T3/%s_p%d.json' % (
                    p, split, 'GVID' if name == 'gvid' else 'VIDEO-S01', len(ks), len(pr), np.mean([Vc[k] for k in ks]), np.mean(list(pr.values())),
                    np.mean([truth[p][(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1]))]['outcome'] for k in ks]), np.mean(rf) if rf else float('nan'), name, p))
    fixed_reads = {}
    for p in (0, 8):                       # pins FIXED in both seeds: their GVID p (0 = read "stayed" in both clips)
        fx = {}
        for meta in glob.glob(base + '/jobs/run_video/clips_gvid/p%d/*/seed*/meta.json' % p):
            m = json.load(open(meta)); g = m.get('gate')
            if not g:
                continue
            sc = meta.split('/')[-3].replace('__', '/')
            for k in g['fixed']:
                fx.setdefault('%s|%d' % (sc, k), set()).add(meta.split('/')[-2])
        both = [k for k, v in fx.items() if len(v) == 2 and k in J['gvid_p%d' % p]['p']]
        fixed_reads['+%d' % p] = dict(pins_fixed_both_seeds=len(both),
                                      mean_gvid_p=float(np.mean([J['gvid_p%d' % p]['p'][k] for k in both])) if both else None,
                                      real_moved_rate=float(np.mean([truth[p][(k.rsplit('|', 1)[0], int(k.rsplit('|', 1)[1]))]['outcome'] for k in both])) if both else None)
    D['fixed_pins'] = fixed_reads
    json.dump(D, open(base + '/T2/scores/decision_m3.json', 'w'), indent=1)
    open(base + '/tables/gvid.csv', 'w').write('\n'.join(rows) + '\n')
    print('M3 GVID:', D['verdict'], json.dumps({k: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4)) for k, v in D.items() if k.startswith('G')}))
    return D


def quick():
    """fabricated: 40 recordings, 6 pins each; GVID = plain video but correct on survivors -> GO expected; GVID = plain -> NO-GO."""
    rng = np.random.default_rng(1)
    truth, Vp, Gp = {}, {}, {}
    for r in range(40):
        s = 'bowling/train/scene_%05d' % r
        for k in range(1, 7):
            mover = k <= 2
            y = int(rng.uniform() < (0.8 if mover else 0.04))
            truth[(s, k)] = dict(outcome=y, split='visible' if mover else 'undecided')
            pv = float(rng.choice([0, 0.5, 1], p=[0.2, 0.3, 0.5])) if mover else float(rng.choice([0, 0.5, 1], p=[0.55, 0.3, 0.15]))
            Vp['%s|%d' % (s, k)] = pv
            Gp['%s|%d' % (s, k)] = pv if mover else (0.0 if y == 0 else pv)
    a = decide(Gp, Vp, Gp, Vp, truth, truth)
    b = decide(Vp, Vp, Vp, Vp, truth, truth)
    print('quick: corrected survivors ->', a['verdict'], round(a['G1_p8_survivors']['mean'], 4), a['ok'])
    print('quick: identical rows ->', b['verdict'], b['ok'])
    assert a['verdict'] == 'GO' and b['verdict'] == 'NO-GO'
    print('QUICK PASS')


if __name__ == '__main__':
    quick() if '--quick' in sys.argv else main(OO)
