"""fig1 (D2; MASTER PLAN §1): plain schematic, greys, boxes and arrows, panels (a)(b)(c).
(a) protocol. (b) predicted move rate per model family against the real rate, (b1) at +8 by what was seen at the end of the
look (movers / survivors), (b2) at +0 by what happened (pins that really moved / stayed); the video is read by a frame rule,
so the same rule applied to the real return frames is drawn next to it (same instrument). (c) per-recording mean Brier (moved,
fell) along +0, +2, +8 with 95 % CIs (pose rows only; the video's Brier includes the read-out's own error).
Every bar comes from tables/fig1b.csv (written here from T2/scores/pins_p*.json and T3/readout_real.json; pins the read-out
could read, 1007 of 1008; mean over pins, 95 % CI by bootstrap over recordings, 10,000, default_rng(0)); panel (c) from
tables/rows_by_point.csv.
    python fig1.py  -> report/fig1.png, report/fig1.pdf, tables/fig1b.csv
"""
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
R = list(csv.DictReader(open(OO + '/tables/rows_by_point.csv')))
ROWS = [('REAL', 'real'), ('READOUT-REAL', 'read-out on\nreal frames'), ('VIDEO', 'video\n(VACE-1.3B)'), ('A0', 'physics\n(A0)'),
        ('STEPB2M', 'learned\n(STEPB2M)'), ('EGB-T_s0', 'EGB-T'), ('EGB-L_s0', 'EGB-L')]
HATCH = {'REAL': '', 'READOUT-REAL': '', 'VIDEO': '....', 'A0': '////', 'STEPB2M': '\\\\\\\\', 'EGB-T_s0': 'xxx', 'EGB-L_s0': '---'}
FACE = {'REAL': '0.25', 'READOUT-REAL': '0.75'}


def get(p, sub, row, col):
    for r in R:
        if r['point'] == str(p) and r['subset'] == sub and r['row'] == row:
            return float(r[col]) if r[col] else None
    return None


def boot_mean(vals_by_rec, B=10000):
    recs = sorted(vals_by_rec)
    s = np.array([np.sum(vals_by_rec[r]) for r in recs]); n = np.array([len(vals_by_rec[r]) for r in recs])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(recs), size=(B, len(recs)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(n.sum()), len(recs)


def table():
    rr = json.load(open(OO + '/T3/readout_real.json'))
    rd = {(s, int(k)): float(v['moved']) for s, d in rr['pins'].items() for k, v in d.items()}
    out = []
    for point, groups in ((8, (('movers', lambda o: o['split'] == 'visible'), ('survivors', lambda o: o['split'] == 'undecided'))),
                          (0, (('really moved', lambda o: o['outcome'] == 1), ('stayed', lambda o: o['outcome'] == 0)))):
        P = json.load(open(OO + '/T2/scores/pins_p%d.json' % point))['pins']
        vid = {(o['scene'], int(o['object'])) for o in P if o['method'] == 'VIDEO'}
        base = {(o['scene'], int(o['object'])): o for o in P if o['method'] == 'A0'}
        for gname, sel in groups:
            keys = [k for k in sorted(vid) if k in rd and sel(base[k])]
            for row, _ in ROWS:
                if row == 'REAL':
                    val = {k: base[k]['outcome'] for k in keys}
                elif row == 'READOUT-REAL':
                    val = {k: rd[k] for k in keys}
                else:
                    pr = {(o['scene'], int(o['object'])): o['p'] for o in P if o['method'] == row}
                    if not all(k in pr for k in keys):
                        continue
                    val = {k: pr[k] for k in keys}
                by = {}
                for k, v in val.items():
                    by.setdefault(k[0], []).append(v)
                m, lo, hi, n, nr = boot_mean(by)
                out.append(dict(point=point, group=gname, row=row, n_pins=n, n_rec=nr, mean=round(m, 4), ci_lo=round(lo, 4),
                                ci_hi=round(hi, 4), source='oov2/T2/scores/pins_p%d.json + oov2/T3/readout_real.json' % point))
    with open(OO + '/tables/fig1b.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    return out


T = table()
fig = plt.figure(figsize=(12, 7.2))
# (a) protocol
ax = fig.add_axes([0.03, 0.56, 0.40, 0.38]); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis('off')
ax.set_title('(a) protocol', loc='left', fontsize=10)
boxes = [(0.2, 'look\n(camera sees)', '0.85'), (3.8, 'away\n(nothing seen)', 'white'), (7.4, 'return\n(score every pin)', '0.85')]
for x, t, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 2.4), 2.4, 1.6, boxstyle='square,pad=0', fc=c, ec='k', lw=1))
    ax.text(x + 1.2, 3.2, t, ha='center', va='center', fontsize=8)
for a, b in ((2.6, 3.8), (6.2, 7.4)):
    ax.add_patch(FancyArrowPatch((a, 3.2), (b, 3.2), arrowstyle='->', mutation_scale=10, color='k', lw=1))
ax.annotate('', xy=(9.9, 1.3), xytext=(0.1, 1.3), arrowprops=dict(arrowstyle='->', color='k', lw=1))
for x, lab in ((1.0, 't_turn'), (2.6, 'look ends\nt_turn + 0, 2 or 8'), (8.6, 't_return')):
    ax.plot([x, x], [1.1, 1.5], color='k', lw=1); ax.text(x, 0.15, lab, ha='center', fontsize=7)
ax.text(0.2, 5.0, 'moved: > 2 cm or tilt > 45 deg from t_turn to t_return;  fell: tilt > 45 deg', fontsize=7.5)
ax.text(0.2, 4.45, 'movers / survivors: seen moving / at rest at the end of the look', fontsize=7.5)


def bars(ax, point, groups, title, real=True):
    rows = [r for r in ROWS if real or r[0] != 'REAL']
    for gi, g in enumerate(groups):
        for i, (row, lab) in enumerate(rows):
            r = [t for t in T if t['point'] == point and t['group'] == g and t['row'] == row]
            x = gi * (len(rows) + 1) + i
            if not r:
                ax.text(x, 0.02, 'not run', rotation=90, ha='center', va='bottom', fontsize=6); continue
            r = r[0]
            ax.bar(x, r['mean'], width=0.8, color=FACE.get(row, 'white'), ec='k', hatch=HATCH[row], lw=0.8)
            if row != 'REAL':
                ax.errorbar(x, r['mean'], yerr=[[r['mean'] - r['ci_lo']], [r['ci_hi'] - r['mean']]], color='k', lw=0.8, capsize=1.5)
            ax.text(x, r['ci_hi'] + 0.02, '%.2f' % r['mean'], ha='center', fontsize=6)
        n = [t for t in T if t['point'] == point and t['group'] == g][0]['n_pins']
        ax.text(gi * (len(rows) + 1) + (len(rows) - 1) / 2, 1.12, '%s (%d pins)' % (g, n), ha='center', fontsize=8, fontweight='bold')
    ax.set_xticks([gi * (len(rows) + 1) + i for gi in range(len(groups)) for i in range(len(rows))])
    ax.set_xticklabels([r[1] for r in rows] * len(groups), fontsize=6, rotation=90)
    ax.set_ylim(0, 1.2); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.tick_params(labelsize=7)
    ax.set_title(title, loc='left', fontsize=9)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


ax = fig.add_axes([0.06, 0.15, 0.42, 0.29])
bars(ax, 8, ('movers', 'survivors'), '(b1) +8, by what was seen: share of pins predicted moved')
ax.set_ylabel('mean predicted p (moved)', fontsize=8)
ax = fig.add_axes([0.54, 0.15, 0.42, 0.29])
bars(ax, 0, ('really moved', 'stayed'), '(b2) +0, by what happened: share predicted moved (ideal 1 / 0)', real=False)
for y in (0.0, 1.0):
    ax.axhline(y, color='0.5', lw=0.6, ls=':')
fig.text(0.06, 0.47, '(b) predicted vs real move rate', fontsize=10)
# (c) Brier along the points
for j, (col, lo, hi, lab) in enumerate((('brier_moved', 'ci_lo', 'ci_hi', 'moved'), ('brier_fell', 'ci_lo_f', 'ci_hi_f', 'fell'))):
    ax = fig.add_axes([0.56 + j * 0.22, 0.62, 0.18, 0.30])
    if j == 0:
        ax.set_title('(c) Brier along the look (all pins, lower is better)', loc='left', fontsize=10)
    sty = [('FROZEN', '0.6', 'o', ':'), ('A0', 'k', 's', '-'), ('STEPB2M', 'k', '^', '--'), ('EGB-T_s0', '0.3', 'D', '-.'), ('CLIMRANK', '0.5', 'x', ':')]
    for row, c, mk, ls in sty:
        xs, ys, el, eh = [], [], [], []
        for k, p in enumerate((0, 2, 8)):
            v = get(p, 'all', row, col)
            if v is None:
                continue
            xs.append(k); ys.append(v); el.append(v - get(p, 'all', row, lo)); eh.append(get(p, 'all', row, hi) - v)
        if xs:
            ax.errorbar(xs, ys, yerr=[el, eh], color=c, marker=mk, ls=ls, lw=1, ms=3, capsize=2,
                        label={'EGB-T_s0': 'EGB-T', 'A0': 'physics (A0)', 'STEPB2M': 'learned (STEPB2M)'}.get(row, row))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['+0', '+2', '+8'], fontsize=7); ax.tick_params(labelsize=7)
    ax.set_xlabel('look: ' + lab, fontsize=8); ax.set_ylim(0, 0.46)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if j == 0:
        ax.legend(fontsize=6, frameon=False, loc='upper right')
fig.text(0.01, 0.01, 'Dev set (126 TRAIN recordings), EXPLORATORY. Bars: tables/fig1b.csv (95 % CI, bootstrap over recordings); '
         '(c): tables/rows_by_point.csv. The video is read by a frame rule; compare it with the same rule on the real frames.', fontsize=6.5)
for ext in ('png', 'pdf'):
    fig.savefig(OO + '/report/fig1.' + ext, dpi=150)
print('fig1 written')
