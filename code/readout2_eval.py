"""Card F step 3: evaluate read-out v2 against rule C12 (a)-(d) on the REAL camera-A frames of the 126 dev recordings.
Everything goes through the read functions themselves: v1 = readout_rule.read, v2 = readout2.read(variant=V).
  floor  = share of pins read as moved by read(A.rgb, A, pins) (frame identical to the reference)
  H, F   = raw tp/(tp+fn), fp/(fp+tn) of the read on the real t_return frame; d' = z((tp+.5)/(n_moved+1)) - z((fp+.5)/(n_stayed+1))
  paired bootstrap over recordings: 10,000 resamples, numpy default_rng(0), same indices for v1 and v2; 95 % CI = 2.5/97.5 pct
  (c): per-fold value of every fitted parameter (R2-RET / R2-RETRGB: none fitted; the inherited 0.5 is reported per fold)
Truth: FROZEN rows of T2/scores/pins_p0.json (identical at p2, p8; checked). Pins: those of T3/readout_real.json.
    PYTHONPATH=.../released-from-rest/src python readout2_eval.py --variant R2-RET [--final]
Writes sys/readout2/eval_<variant>.json; with --final also T3/readout2_real.json (format of readout_real.json, v2 reads) and
tables/readout2_real.csv. Refuses to overwrite.
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import norm

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
sys.path.insert(1, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
from readout_rule import read as read1, hsv  # noqa: E402
from readout2 import read as read2  # noqa: E402
from scipy.ndimage import binary_erosion  # noqa: E402
from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
FOLDS = '/pscratch/sd/b/bobby/rfr_b/data/gs_physics/roles/folds_by_layout_177_minimal.json'


def dprime(tp, fn, fp, tn):
    return norm.ppf((tp + .5) / (tp + fn + 1)) - norm.ppf((fp + .5) / (fp + tn + 1))


def counts(rows, key):
    t = np.array([r['truth'] for r in rows], bool); m = np.array([r[key] for r in rows], bool)
    return int((m & t).sum()), int((~m & t).sum()), int((m & ~t).sum()), int((~m & ~t).sum())


def main():
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment (as the readers)'
    V = sys.argv[sys.argv.index('--variant') + 1]; final = '--final' in sys.argv
    dest = OO + '/sys/readout2/eval_%s.json' % V
    outs = ([OO + '/T3/readout2_real.json', OO + '/tables/readout2_real.csv'] if final else [dest])   # --final: the eval json of the same run is checked for equality instead
    for f in outs:
        if os.path.exists(f):
            sys.exit('refusing to overwrite ' + f)
    rr = json.load(open(OO + '/T3/readout_real.json'))
    T = {}
    for k in (0, 2, 8):
        T[k] = {(o['scene'], int(o['object'])): o['outcome'] for o in json.load(open(OO + '/T2/scores/pins_p%d.json' % k))['pins'] if o['method'] == 'FROZEN'}
    assert T[0] == T[2] == T[8]
    folds = json.load(open(FOLDS))['fold']
    scenes = sorted(rr['frames']); assert len(scenes) == 126 and all(s in folds for s in scenes)
    rows, pins_out = [], {}
    for s in scenes:
        fr = rr['frames'][s]; seq = g.Seq(s)
        A = sm.Cam(seq, fr['camera'], fr['t_turn']); R = sm.Cam(seq, fr['camera'], fr['t_return'])
        pins = sorted(int(k) for k in rr['pins'][s])
        r1, _ = read1(R.rgb, A, pins); a1, _ = read1(A.rgb, A, pins)
        r2, _ = read2(R.rgb, A, pins, variant=V); a2, _ = read2(A.rgb, A, pins, variant=V)
        assert set(r1) == set(r2) == set(a1) == set(a2) == set(pins), s
        hA, sA, vA = hsv(A.rgb)
        pins_out[s] = {}
        for k in pins:
            reg = binary_erosion(A.ids == k, iterations=2); sat = sA[reg] >= 0.25
            hk = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(hA[reg][sat]))))))
            tr = int(T[0][(s, k)]); assert tr == int(rr['pins'][s][str(k)]['truth'])
            rows.append(dict(scene=s, obj=k, fold=int(folds[s]), truth=tr, v1=not r1[k]['stayed'], v2=not r2[k]['stayed'],
                             v1_floor=not a1[k]['stayed'], v2_floor=not a2[k]['stayed'], frac2=r2[k]['frac'],
                             hk=hk, val_med=float(np.median(vA[reg]))))
            pins_out[s][str(k)] = dict(moved=not r2[k]['stayed'], frac=r2[k]['frac'], truth=tr)
        print(s[-5:], flush=True)
    n = len(rows)
    res = {}
    for key in ('v1', 'v2'):
        tp, fn, fp, tn = counts(rows, key)
        res[key] = dict(tp=tp, fn=fn, fp=fp, tn=tn, H=tp / (tp + fn), F=fp / (fp + tn), dprime=dprime(tp, fn, fp, tn),
                        floor=float(np.mean([r[key + '_floor'] for r in rows])), floor_n=int(sum(r[key + '_floor'] for r in rows)))
    # paired bootstrap over recordings
    idx = {s: [i for i, r in enumerate(rows) if r['scene'] == s] for s in scenes}
    C = {key: np.array([counts([rows[i] for i in idx[s]], key) for s in scenes]) for key in ('v1', 'v2')}   # 126 x 4
    rng = np.random.default_rng(0); B = 10000
    bs = {k: np.empty(B) for k in ('d1', 'd2', 'dd', 'H1', 'H2', 'dH', 'F2', 'fl2')}
    fl2 = np.array([sum(rows[i]['v2_floor'] for i in idx[s]) for s in scenes]); npin = np.array([len(idx[s]) for s in scenes])
    for b in range(B):
        j = rng.integers(0, len(scenes), len(scenes))
        c1 = C['v1'][j].sum(0); c2 = C['v2'][j].sum(0)
        bs['d1'][b] = dprime(*c1); bs['d2'][b] = dprime(*c2); bs['dd'][b] = bs['d2'][b] - bs['d1'][b]
        bs['H1'][b] = c1[0] / (c1[0] + c1[1]); bs['H2'][b] = c2[0] / (c2[0] + c2[1]); bs['dH'][b] = bs['H2'][b] - bs['H1'][b]
        bs['F2'][b] = c2[2] / (c2[2] + c2[3]); bs['fl2'][b] = fl2[j].sum() / npin[j].sum()
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
    dd = res['v2']['dprime'] - res['v1']['dprime']; dH = res['v2']['H'] - res['v1']['H']
    perfold = {}
    for f in sorted({r['fold'] for r in rows}):
        rf = [r for r in rows if r['fold'] == f]
        perfold[f] = dict(recordings=len({r['scene'] for r in rf}), pins=len(rf), threshold=0.5, fitted=False,
                          v1=counts(rf, 'v1'), v2=counts(rf, 'v2'), v2_floor=int(sum(r['v2_floor'] for r in rf)))
    rule = dict(a_floor_le_002=res['v2']['floor'] <= 0.02, b_dprime_ci_above_0=ci['dd'][0] > 0, b_hit_not_lower_by_003=dH >= -0.03,
                c_crossfit='no fitted parameter (inherited constants); per-fold values in per_fold', d_inputs='F, A.rgb, A.ids only')
    rule['ADOPT'] = bool(rule['a_floor_le_002'] and rule['b_dprime_ci_above_0'] and rule['b_hit_not_lower_by_003'])
    # diagnosis extras (reference-only quantities, truth for v1 composition)
    fl1 = [r for r in rows if r['v1_floor']]
    diag = dict(v1_floor_hk=[float(np.percentile([r['hk'] for r in fl1], q)) for q in (5, 50, 95)],
                v1_floor_valmed=[float(np.percentile([r['val_med'] for r in fl1], q)) for q in (5, 50, 95)],
                other_valmed=[float(np.percentile([r['val_med'] for r in rows if not r['v1_floor']], q)) for q in (5, 50, 95)],
                v1_floor_scenes=len({r['scene'] for r in fl1}),
                v1_floor_then_v2=dict(truth_moved_read_moved=sum(r['v2'] and r['truth'] for r in fl1), truth_moved_n=sum(r['truth'] for r in fl1),
                                      truth_stayed_read_moved=sum(r['v2'] and not r['truth'] for r in fl1), truth_stayed_n=sum(1 - r['truth'] for r in fl1)),
                miss_hk_v1=[r['hk'] for r in rows if r['truth'] and not r['v1']],
                changes=dict(v1moved_v2stayed_truth1=sum(r['v1'] and not r['v2'] and r['truth'] for r in rows),
                             v1moved_v2stayed_truth0=sum(r['v1'] and not r['v2'] and not r['truth'] for r in rows),
                             v1stayed_v2moved_truth1=sum(r['v2'] and not r['v1'] and r['truth'] for r in rows),
                             v1stayed_v2moved_truth0=sum(r['v2'] and not r['v1'] and not r['truth'] for r in rows)))
    summ = dict(variant=V, recordings=len(scenes), pins=n, v1=res['v1'], v2=res['v2'], d_dprime=dd, d_H=dH, ci95=ci, bootstrap=dict(B=B, seed=0, unit='recording'),
                rule=rule, per_fold=perfold, diag=diag)
    print(json.dumps({k: summ[k] for k in ('v1', 'v2', 'd_dprime', 'd_H', 'rule')}))
    print('ci', json.dumps(ci)); print('diag', json.dumps({k: v for k, v in diag.items() if k != 'miss_hk_v1'}))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        old = json.load(open(dest))['summary']; assert json.dumps(old['v2'], sort_keys=True) == json.dumps(json.loads(json.dumps(res['v2'])), sort_keys=True), 'differs from ' + dest
        print('identical to', dest)
    else:
        json.dump(dict(summary=summ, rows=rows, source='code/readout2_eval.py'), open(dest, 'w'))
    if final:
        s2 = res['v2']
        json.dump(dict(summary=dict(recordings=len(scenes), scored_pins=rr['summary']['scored_pins'], readable_pins=n,
                                    accuracy=(s2['tp'] + s2['tn']) / n, tp=s2['tp'], fn=s2['fn'], fp=s2['fp'], tn=s2['tn'], recall_moved=s2['H'],
                                    readout='code/readout2.py variant ' + V, floor_identical_frame=s2['floor']),
                       frames=rr['frames'], pins=pins_out), open(OO + '/T3/readout2_real.json', 'w'), indent=0)
        with open(OO + '/tables/readout2_real.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['version', 'pins', 'tp', 'fn', 'fp', 'tn', 'H', 'H_ci_lo', 'H_ci_hi', 'F', 'dprime', 'dprime_ci_lo', 'dprime_ci_hi', 'floor', 'source'])
            for key, lab, hk_, dk in (('v1', 'v1 readout_rule', 'H1', 'd1'), ('v2', 'v2 ' + V, 'H2', 'd2')):
                r = res[key]
                w.writerow([lab, n, r['tp'], r['fn'], r['fp'], r['tn'], '%.4f' % r['H'], '%.4f' % ci[hk_][0], '%.4f' % ci[hk_][1], '%.4f' % r['F'],
                            '%.4f' % r['dprime'], '%.4f' % ci[dk][0], '%.4f' % ci[dk][1], '%.4f' % r['floor'], 'code/readout2_eval.py'])
            w.writerow(['v2 minus v1 (paired)', n, '', '', '', '', '%.4f' % dH, '%.4f' % ci['dH'][0], '%.4f' % ci['dH'][1],
                        '%.4f' % (res['v2']['F'] - res['v1']['F']), '%.4f' % dd, '%.4f' % ci['dd'][0], '%.4f' % ci['dd'][1],
                        '%.4f' % (res['v2']['floor'] - res['v1']['floor']), 'bootstrap 10000 over 126 recordings, default_rng(0)'])
            w.writerow(['rule C12', '', '', '', '', '', '', '', '', '', '', '', '', '', 'ADOPT' if rule['ADOPT'] else 'KEEP V1'])


main()
