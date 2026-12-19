"""v1 "Does it overfit?" (the instructor's question): table, macros and figure, generated from overfit/results/*.json only (no number typed by
hand). Tests that have not run yet are shown as "running" / "pending", never guessed. Session B, 2026-12-12.
    python3 v1_overfit.py   ->  tables/ovf_summary.csv, report/v1/table_overfit.tex, report/v1/overfit_macros.tex,
                                 report/v1/figp_overfit.{pdf,png}
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
R = OO + '/overfit/results/'
V1 = OO + '/report/v1/'


def load(n):
    return json.load(open(R + n)) if os.path.exists(R + n) else None


def f3(x, sign=True):
    return ('%+.3f' if sign else '%.3f') % x


def ci(m, lo, hi, sign=True):
    return '%s [%s, %s]' % (f3(m, sign), f3(lo, sign), f3(hi, sign))


def tex(s):
    import re
    return re.sub(r'(?<![\w.])-(?=\d)', r'\\m', s.replace('%', r'\%').replace('_', r'\_').replace('&', r'\&'))


def main():
    T1, T2c, T3 = load('T1.json'), load('T2c.json'), load('T3.json')
    T2, T2b, T4c, T5, T6 = load('T2.json'), load('T2b.json'), load('T4c.json'), load('T5.json'), load('T6.json')
    rows, M = [], {}
    b = T1['b_layout']
    M['ovfOneMinMM'] = '%.1f' % b['closest_cross_fold_worst_pin_mm']['min']
    M['ovfOneMedMM'] = '%.1f' % b['closest_cross_fold_worst_pin_mm']['median']
    M['ovfOneMedEqMM'] = '%.1f' % b['closest_cross_fold_worst_pin_mm_equal_count']['median']
    M['ovfOneNTwenty'] = '%d' % b['closest_cross_fold_worst_pin_mm']['n_below_20']
    M['ovfOneNRec'] = '%d' % T1['n_recordings']
    M['ovfOneFlags'] = '%d' % T1['c_phash']['flagged_cross_fold']
    M['ovfOneHashed'] = '%d' % T1['c_phash']['hashed']
    rows.append(dict(test='T1', q='Did a held-out recording or layout leak into training?',
                     res='%d shared ids; %d cross-fold pairs with every pin within 10 mm; %s pHash flags, %d confirmed; closest cross-fold layout: every pin within %s mm (median %s mm)' % (
                         T1['a_ids']['n_shared'], b['cross_fold_same_place'], M['ovfOneFlags'], T1['c_phash']['confirmed'], M['ovfOneMinMM'], M['ovfOneMedMM']),
                     rule='0 shared ids, 0 cross-fold same-place pairs, 0 confirmed flags', verdict=T1['verdict'] + ' (thin margin)'))
    # T2
    if T2 and T2.get('points'):
        pts = T2['points']
        res = '; '.join('+%s: %s' % (k[1:], ci(v['did'], v['lo'], v['hi'])) for k, v in pts.items())
        for k, v in pts.items():
            M['ovfTwoDiD' + {'+0': 'Zero', '+2': 'Two', '+8': 'Eight'}[k]] = ci(v['did'], v['lo'], v['hi'])
        verdict = T2['verdict']
    else:
        res, verdict = 'running (GPU)', 'pending'
    rows.append(dict(test='T2', q='Is the adapter better on recordings it trained on? (DiD vs plain model, moved Brier)', res=res,
                     rule='OVERFIT if DiD > +0.02 with CI > 0 (Holm over looks)', verdict=verdict))
    if T2b and T2b.get('pooled'):
        L = T2b['pooled']['lora']; Bs = T2b['pooled']['base']
        res = 'held-out / train $-$ 1: adapter %s; plain %s' % (ci(*L), ci(*Bs)); verdict = T2b['verdict']
        M['ovfTwoBLora'] = ci(*L); M['ovfTwoBBase'] = ci(*Bs)
    else:
        res, verdict = 'running (GPU)', 'pending'
    rows.append(dict(test='T2b', q='Is its training loss lower on its own training windows?', res=res, rule='OVERFIT-LOSS if > 5 % with CI > 0', verdict=verdict))
    # T2c
    worst = max(((k, v) for k, v in T2c.items() if isinstance(v, dict)), key=lambda kv: kv[1]['diff'])
    names = {'T-PLATT': 'A0+Platt', 'L-PLATT': 'learned sim.+Platt', 'TSEL': 'TSEL', 'STACK': 'STACK'}
    M['ovfTwoCWorst'] = ci(worst[1]['diff'], worst[1]['lo'], worst[1]['hi'])
    M['ovfTwoCWorstRow'] = names[worst[0].split('|')[0]] + ' at ' + worst[0].split('|')[1]
    sel = [v for k, v in T2c.items() if isinstance(v, dict) and k.split('|')[0] in ('TSEL', 'STACK')]
    M['ovfTwoCSelMax'] = '%.3f' % max(max(abs(v['lo']), abs(v['hi'])) for v in sel)
    rows.append(dict(test='T2c', q='Do the small fits (Platt, TSEL, STACK) do better on recordings they were fitted on?',
                     res='largest out-of-fit minus in-fit Brier: %s (%s); every other row/look smaller' % (M['ovfTwoCWorst'], M['ovfTwoCWorstRow']),
                     rule='OVERFIT if > +0.01 with CI > 0', verdict='OVERFIT' if any(v['overfit'] for v in T2c.values() if isinstance(v, dict)) else 'no overfit'))
    # T3
    P = T3['points']
    d = {k: P[k]['lora_pins|LORA_OOV|k1'] for k in P}
    for k, v in d.items():
        M['ovfThree' + {'+0': 'Zero', '+2': 'Two', '+8': 'Eight'}[k]] = ci(v['diff'], v['lo'], v['hi'])
        M['ovfThreeCopyKFive' + {'+0': 'Zero', '+2': 'Two', '+8': 'Eight'}[k]] = '%.3f' % P[k]['lora_pins|copy_k5']['mean']
        M['ovfThreeLora' + {'+0': 'Zero', '+2': 'Two', '+8': 'Eight'}[k]] = '%.3f' % v['row']
        M['ovfThreeCopyKOne' + {'+0': 'Zero', '+2': 'Two', '+8': 'Eight'}[k]] = '%.3f' % v['copy']
        tb = P[k]['T3b']
        M['ovfThreeB' + {'+0': 'Zero', '+2': 'Two', '+8': 'Eight'}[k]] = ci(tb['diff'], tb['lo'], tb['hi'])
    beats = [k for k, v in d.items() if v['beats']]
    rows.append(dict(test='T3', q='Does the adapter beat copying the outcomes of its nearest training recording? (adapter $-$ copy)',
                     res='; '.join('+%s: %s' % (k[1:], ci(v['diff'], v['lo'], v['hi'])) for k, v in d.items()),
                     rule='clearly beats if CI < 0', verdict='beats the copy at %s only' % ', '.join(beats) if beats else 'never beats the copy'))
    rows.append(dict(test='T3b', q='Do its errors follow that training recording more than the plain model\'s do?',
                     res='; '.join('+%s: %s' % (k[1:], ci(P[k]['T3b']['diff'], P[k]['T3b']['lo'], P[k]['T3b']['hi'])) for k in P),
                     rule='MEMORISING if > +0.10 with CI > 0', verdict='MEMORISING' if any(P[k]['T3b']['memorising'] for k in P) else 'no memorisation'))
    # T4c, T5, T6
    if T4c and T4c.get('points') and not any('verdict' in v for v in T4c['points'].values()):
        p0 = T4c['points']['+0']; p8 = T4c['points']['+8']
        res = 'recall +0: %s; Brier +0: %s, +8: %s' % (ci(p0['recall_diff']['mean'], p0['recall_diff']['lo'], p0['recall_diff']['hi']),
                                                     ci(p0['brier_diff']['mean'], p0['brier_diff']['lo'], p0['brier_diff']['hi']),
                                                     ci(p8['brier_diff']['mean'], p8['brier_diff']['lo'], p8['brier_diff']['hi']))
        verdict = T4c['verdict']
    else:
        res, verdict = 'running (GPU)', 'pending'
    rows.append(dict(test='T4c', q='Does the fold-0 adapter carry over to a scene type it never saw (cube\\_stacks)? (adapter $-$ plain)', res=res,
                     rule='transfers if recall CI > 0; breaks if Brier CI > 0', verdict=verdict))
    if T5 and 'E2_change' in T5:
        res = 'E2 (motion removed) change: %s; E1 (mirror) agreement: %s' % (ci(T5['E2_change']['D'], T5['E2_change']['lo'], T5['E2_change']['hi']),
                                                                           ci(T5['E1_agreement']['D'], T5['E1_agreement']['lo'], T5['E1_agreement']['hi']))
        verdict = T5['verdict']
    else:
        res, verdict = 'running (GPU)', 'pending'
    rows.append(dict(test='T5', q='Does it ignore edits to the input on training recordings? (train $-$ held-out, beyond plain)', res=res,
                     rule='MEMORIZER if < $-$0.10 with CI < 0', verdict=verdict))
    if T6 and T6.get('summary'):
        sm = T6['summary']
        res = '; '.join('%s%%, +%s: %s' % (k.split('|')[0], k.split('|')[1][1:], ci(v['diff_small_minus_full'], v['lo'], v['hi'])) for k, v in sorted(sm.items()) if k.startswith('25'))
        verdict = T6['verdict']
    else:
        res, verdict = 'running (GPU)', 'pending'
    rows.append(dict(test='T6', q='Does it get worse on held-out folds when trained on 25 % of the recordings? (25 % $-$ 100 %)', res=res,
                     rule='OVERFITS-AT-SMALL-DATA if > +0.02, CI > 0, and the loss gap grows', verdict=verdict))
    with open(OO + '/tables/ovf_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['test', 'q', 'res', 'rule', 'verdict']); w.writeheader(); w.writerows(rows)
    # table
    t = [r'\begin{table*}[t]\centering\scriptsize\setlength{\tabcolsep}{3pt}',
         r"\caption{Does anything overfit? (The instructor's question.) Each test and its rule were written before it ran (Appendix~I). Dev set only; 95\,\% bootstrap CIs over recordings. ``running'': GPU part not finished when this PDF was built.}\label{tab:overfit}",
         r'\begin{tabular}{@{}p{0.025\linewidth}p{0.26\linewidth}p{0.37\linewidth}p{0.17\linewidth}p{0.11\linewidth}@{}}\toprule',
         r'\textbf{} & \textbf{question} & \textbf{result} & \textbf{rule (written first)} & \textbf{verdict}\\\midrule']
    for r in rows:
        t.append('%s & %s & %s & %s & %s\\\\' % (r['test'], r['q'].replace('%', r'\%'), tex(r['res']).replace('\\$', '$'), r['rule'].replace('%', r'\%'), tex(r['verdict'])))
    t += [r'\bottomrule\end{tabular}\end{table*}']
    open(V1 + 'table_overfit.tex', 'w').write('\n'.join(t) + '\n')
    cases(T1, M)
    gpu = [r for r in rows if r['test'] in ('T2', 'T2b', 'T4c', 'T5', 'T6')]
    done = [r for r in gpu if r['verdict'] != 'pending']
    if not done:
        M['ovfGPUSentence'] = ('The remaining five tests need GPU time and were still running when this PDF was built: the adapter on its own training '
                               'recordings against held-out ones, its loss on training against held-out windows, a scene type it never saw, edits of the input, '
                               'and training on a quarter of the data.')
    else:
        M['ovfGPUSentence'] = 'GPU tests: ' + '; '.join('%s: %s (%s)' % (r['test'], r['verdict'], r['res']) for r in done) + ('. Still running: ' + ', '.join(r['test'] for r in gpu if r['verdict'] == 'pending') + '.' if len(done) < len(gpu) else '.')
    open(V1 + 'overfit_macros.tex', 'w').write(''.join('\\newcommand{\\%s}{%s}\n' % (k, tex(v).replace('\\$', '$')) for k, v in sorted(M.items())))
    figure(T1, T3, T2)
    print('rows', len(rows), 'macros', len(M), '| verdicts:', '; '.join('%s %s' % (r['test'], r['verdict']) for r in rows))


def cases(T1, M):
    """failure cases, chosen by rules written here before looking at them: (A) the closest cross-fold layout pair (T1);
    (B) the held-out recording with the largest adapter moved Brier at +0 (T3 pins). Numbers only, from the results files."""
    import sys
    sys.path.insert(0, OO + '/code')
    import ovf_t1
    D = json.load(open(R + 'T3_pins.json'))['+0']
    pins = D['pins']
    by = {}
    for q in pins:
        by.setdefault(q['scene'], []).append(q)
    cp = T1['b_layout']['closest_cross_fold_pair']; a, b = cp['a'], cp['b']
    M['ovfCaseAa'] = a.split('_')[-1]; M['ovfCaseAb'] = b.split('_')[-1]; M['ovfCaseAmm'] = '%.1f' % cp['worst_pin_mm']
    M['ovfCaseAfa'] = '%d' % cp['fold_a']; M['ovfCaseAfb'] = '%d' % cp['fold_b']
    roles = {r['scene_id']: r for r in map(json.loads, open(ovf_t1.ROLES))}
    M['ovfCaseAscored'] = 'both' if (a in by and b in by) else ('only %s' % (a if a in by else b).split('_')[-1] if (a in by or b in by) else 'neither')
    if not (a in by and b in by):                 # rule (A'): the closest cross-fold pair among scored dev recordings, for outcomes
        fold = {k: int(x) for k, x in json.load(open(ovf_t1.FOLDS))['fold'].items()}
        Ls = {s: ovf_t1.layout(s, roles) for s in by}
        best = min(((ovf_t1.match(Ls[x]['P'], Ls[y]['P'])[1], x, y) for x in by for y in by if x < y and fold[x] != fold[y]))
        a, b = best[1], best[2]
        M['ovfCaseAPa'] = a.split('_')[-1]; M['ovfCaseAPb'] = b.split('_')[-1]; M['ovfCaseAPmm'] = '%.1f' % best[0]
    if a in by and b in by:
        La, Lb = ovf_t1.layout(a, roles), ovf_t1.layout(b, roles)
        ida = [p for p in roles[a]['pins'] if p not in La['never_valid']]; idb = [p for p in roles[b]['pins'] if p not in Lb['never_valid']]
        from scipy.optimize import linear_sum_assignment
        Dm = np.linalg.norm(La['P'][:, None, :2] - Lb['P'][None, :, :2], axis=2)
        r_, c_ = linear_sum_assignment(Dm)
        ya = {q['object']: q['truth'] for q in by[a]}; yb = {q['object']: q['truth'] for q in by[b]}
        pairs = [(ida[i], idb[j]) for i, j in zip(r_, c_) if ida[i] in ya and idb[j] in yb]
        M['ovfCaseAn'] = '%d' % len(pairs)
        M['ovfCaseAdiff'] = '%d' % sum(ya[i] != yb[j] for i, j in pairs)
        M['ovfCaseAmovA'] = '%d' % sum(ya.values()); M['ovfCaseAmovB'] = '%d' % sum(yb.values())
    held = {s: v for s, v in by.items() if all(q['in_lora_set'] for q in v[:1])}
    br = {s: np.mean([(q['lora'] - q['truth']) ** 2 for q in v if q['in_lora_set']]) for s, v in by.items() if any(q['in_lora_set'] for q in v)}
    w = max(br, key=br.get); v = [q for q in by[w] if q['in_lora_set']]
    M['ovfCaseBrec'] = w.split('_')[-1]; M['ovfCaseBbrier'] = '%.2f' % br[w]; M['ovfCaseBn'] = '%d' % len(v)
    M['ovfCaseBtrue'] = '%d' % sum(q['truth'] for q in v); M['ovfCaseBlora'] = '%d' % sum(q['lora'] >= 0.5 for q in v)
    M['ovfCaseBbase'] = '%d' % sum(q['base'] >= 0.5 for q in v); M['ovfCaseBcopy'] = '%d' % sum(q['copy1'] == 1 for q in v)
    M['ovfCaseBnb'] = D['nearest'][w].split('_')[-1]
    M['ovfCaseBagree'] = '%d' % sum((q['lora'] >= 0.5) == (q['copy1'] >= 0.5) for q in v)
    M['ovfCopyAccZero'] = '%.0f' % (100 * np.mean([q['copy1'] == q['truth'] for q in pins if q['in_lora_set']]))


def figure(T1, T3, T2):
    nr = list(csv.DictReader(open(OO + '/tables/ovf_t1_nearest.csv')))
    anyc = np.array([float(r['min_cross_fold_max_mm']) for r in nr]); eqc = np.array([float(r['min_cross_fold_max_mm_equal_count']) for r in nr])
    fig = plt.figure(figsize=(13.5, 3.9))
    ax = fig.add_axes([0.05, 0.16, 0.27, 0.68])
    bins = np.arange(0, 62, 2.5)
    ax.hist(np.clip(eqc, 0, 60), bins=bins, color='0.65', edgecolor='black', lw=0.5, label='same pin count')
    ax.hist(np.clip(anyc, 0, 60), bins=bins, histtype='step', color='black', lw=1.2, label='any pin count (subsets)')
    ax.axvline(10, color='black', ls='--', lw=1); ax.text(9.4, ax.get_ylim()[1] * 0.97, 'same place\n(< 10 mm):\nnone', fontsize=7.5, va='top', ha='right')
    ax.set_xlabel('closest other-fold layout: worst pin (mm; last bar >= 60)'); ax.set_ylabel('recordings (of %d)' % len(nr))
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.set_title('(a) held-out recordings are new, the rack is not', fontsize=10.5, loc='left')
    ax = fig.add_axes([0.39, 0.16, 0.27, 0.68])
    P = T3['points']; pts = ['+0', '+2', '+8']; w = 0.2
    series = [('copy nearest (k = 1)', lambda p: P[p]['lora_pins|copy_k1']['mean'], 'white'),
              ('copy 5 nearest (k = 5)', lambda p: P[p]['lora_pins|copy_k5']['mean'], '0.85'),
              ('plain VACE-1.3B', lambda p: P[p]['lora_pins|BASE_VACE|k1']['row'], '0.6'),
              ('LORA-OOV', lambda p: P[p]['lora_pins|LORA_OOV|k1']['row'], '0.25')]
    for j, (lab, f, c) in enumerate(series):
        ax.bar([i + (j - 1.5) * w for i in range(3)], [f(p) for p in pts], w, color=c, edgecolor='black', lw=0.6, label=lab)
    for i, p in enumerate(pts):
        tb = P[p]['T3b']
        ax.text(i, 0.50, 'errors follow copy\n(LoRA $-$ plain)\n%+.3f [%+.3f, %+.3f]' % (tb['diff'], tb['lo'], tb['hi']), ha='center', fontsize=6.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(['look +0', 'look +2', 'look +8']); ax.set_ylim(0, 0.78)
    ax.set_ylabel('all-pin moved Brier (lower is better)'); ax.legend(frameon=False, fontsize=7.5, loc='upper left', ncol=2)
    ax.set_title('(b) copying the nearest training recording', fontsize=10.5, loc='left')
    ax = fig.add_axes([0.73, 0.16, 0.25, 0.68])
    ax.set_title('(c) trained-on vs held-out recordings', fontsize=10.5, loc='left')
    if T2 and T2.get('points'):
        for i, p in enumerate(pts):
            v = T2['points'][p]
            ax.errorbar([i], [v['did']], yerr=[[v['did'] - v['lo']], [v['hi'] - v['did']]], fmt='s', color='black', capsize=3)
        ax.axhline(0, color='black', lw=0.8); ax.axhline(0.02, color='black', ls=':', lw=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels(['+0', '+2', '+8'])
        ax.set_ylabel('DiD: [adapter $-$ plain] held-out $-$ trained-on')
    else:
        ax.axis('off'); ax.text(0.5, 0.5, 'T2 (GPU) running:\nadapter on 26 of its own training\nrecordings per fold vs held-out,\nplain model as control', ha='center', va='center', fontsize=9)
    for ext in ('pdf', 'png'):
        fig.savefig(V1 + 'figp_overfit.' + ext, dpi=200)


if __name__ == '__main__':
    main()
