"""Print-size copy of fig2.py for the 8-page paper (6.875 in wide, text >= 6 pt); same data and code path.
fig2, mechanism (D2): survivors at +8, how much each teacher variant over-predicts motion, against rule C.
(a) mean over-prediction per recording (predicted - real move rate on survivor pins), 95 % bootstrap CI, for A0, the T1 variants
    (A0N4000, A0FIX, A0FPS16, A0FPS20) when scored, ORACLE (background, PAUSED by G0d) and STEPB2M; dashed line = 50 % of A0
    (rule C's first condition).
(b) the paired difference variant - A0 with its CI (rule C's second condition: entirely below 0).
(c) movers' moved-Brier, variant - A0 (rule C's third condition: not worse by more than +0.01).
Plain black/grey, boxes and lines; PNG and PDF. Sources: tables/overprediction_p8_survivors.csv, tables/paired_differences.csv.
Rows not yet scored are left out and named in the caption."""
import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
ORDER = [('A0', 'A0 (teacher)'), ('A0N4000', 'N 4000'), ('A0FIX', 'fixed pins'), ('A0FPS16', 'clock 16 fps'), ('A0FPS20', 'clock 20 fps'),
         ('ORACLE', 'ORACLE*'), ('STEPB2M', 'learned')]
O = {r['row']: r for r in csv.DictReader(open(OO + '/tables/overprediction_p8_survivors.csv'))}
PD = list(csv.DictReader(open(OO + '/tables/paired_differences.csv')))
rows = [(k, lab) for k, lab in ORDER if k in O]
missing = [lab for k, lab in ORDER if k not in O]
fig, axs = plt.subplots(1, 3, figsize=(6.875, 2.2), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
y = list(range(len(rows)))[::-1]
ax = axs[0]
for yi, (k, lab) in zip(y, rows):
    r = O[k]; m, lo, hi = float(r['mean_overprediction']), float(r['ci_lo']), float(r['ci_hi'])
    c = '0.55' if k in ('ORACLE', 'STEPB2M') else 'k'
    ax.plot([lo, hi], [yi, yi], color=c, lw=0.9); ax.plot([m], [yi], 'o', color=c, ms=2.5)
a0 = float(O['A0']['mean_overprediction'])
ax.axvline(0, color='0.75', lw=0.8); ax.axvline(0.5 * a0, color='k', ls='--', lw=0.8)
ax.text(0.5 * a0, 0.02, ' 50 % of A0', fontsize=5.5, va='bottom', transform=ax.get_xaxis_transform())
ax.set_yticks(y); ax.set_yticklabels([lab for _, lab in rows], fontsize=6)
ax.set_xlabel('predicted $-$ real move rate', fontsize=6.5); ax.set_title('(a) over-prediction, +8 survivors', loc='left', fontsize=7)
ax = axs[1]
for yi, (k, lab) in zip(y, rows):
    r = O[k]
    if k == 'A0':
        continue
    m, lo, hi = float(r['paired_minus_A0']), float(r['ci_lo_paired']), float(r['ci_hi_paired'])
    ax.plot([lo, hi], [yi, yi], color='k', lw=0.9); ax.plot([m], [yi], 's', color='k', ms=2.5)
ax.axvline(0, color='0.5', lw=0.8)
ax.set_yticks(y); ax.set_yticklabels([]); ax.set_xlabel('variant $-$ A0 (paired)', fontsize=6.5)
ax.set_title('(b) paired difference', loc='left', fontsize=7)
ax = axs[2]
for yi, (k, lab) in zip(y, rows):
    q = [r for r in PD if r['point'] == '8' and r['subset'] == 'visible' and r['target'] == 'moved' and r['a'] == k and r['b'] == 'A0']
    if not q:
        continue
    r = q[0]; m, lo, hi = float(r['mean_a_minus_b']), float(r['ci_lo']), float(r['ci_hi'])
    ax.plot([lo, hi], [yi, yi], color='k', lw=0.9); ax.plot([m], [yi], 'D', color='k', ms=2.2)
ax.axvline(0, color='0.5', lw=0.8); ax.axvline(0.01, color='k', ls='--', lw=0.8)
ax.set_yticks(y); ax.set_yticklabels([]); ax.set_xlabel('movers: moved Brier, variant $-$ A0', fontsize=6.5)
ax.set_title('(c) movers not hurt (< +0.01)', loc='left', fontsize=7)
for a in axs:
    a.tick_params(labelsize=6, width=0.6, length=2)
    [sp.set_linewidth(0.6) for sp in a.spines.values()]
cap = '95 % bootstrap CIs over recordings (10,000, default_rng(0)). *ORACLE: background only (PAUSED by G0d).'
if missing:
    cap += ' Not yet scored: ' + ', '.join(missing) + '.'
fig.tight_layout(pad=0.3, w_pad=0.6)
for ext in ('png', 'pdf'):
    fig.savefig(OO + '/report/figp_mech.' + ext, dpi=300)
print('fig2 rows', [k for k, _ in rows], 'missing', missing)
