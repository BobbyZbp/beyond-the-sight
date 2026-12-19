"""Paper v1 appendix generator (session B, 2026-12-12). Converts existing sources to LaTeX; no number is typed by hand.
Inputs: report/appendix_A_rules.md, report/appendix_BCE.md, tables/main_table.csv, tables/v1_video_ci.csv,
logs/method_variants.jsonl, /pscratch/sd/b/bobby/rfr_b/ledger.md. Output: report/v1/appendix_gen.tex
Usage: python3 -I code/v1_appendix.py"""
import collections
import csv
import json
import re

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
OUT = OO + '/report/v1/appendix_gen.tex'


def esc(s):
    s = s.replace('\\', '/')
    for a, b in (('&', r'\&'), ('%', r'\%'), ('#', r'\#'), ('_', r'\_'), ('$', r'\$'), ('~', r'\textasciitilde{}'),
                 ('^', r'\textasciicircum{}'), ('>=', r'$\geq$'), ('<=', r'$\leq$'), ('->', r'$\rightarrow$'),
                 ('<', r'$<$'), ('>', r'$>$')):
        s = s.replace(a, b)
    s = re.sub(r'`([^`]*)`', r'\\texttt{\1}', s)
    s = re.sub(r'\*\*([^*]*)\*\*', r'\\textbf{\1}', s)
    s = s.replace('\u2212', '-').replace('\u2013', '--').replace('\u2014', '---')
    return s


def md_to_tex(path, skip_title=True, fixes=()):
    lines = open(path).read().split('\n')
    out, table = [], []

    def flush():
        if not table:
            return
        rows = [[c.strip() for c in l.strip().strip('|').split('|')] for l in table if not re.match(r'^\|\s*-', l)]
        n = max(len(r) for r in rows)
        w = (0.98 - 0.012 * n) / n
        out.append(r'{\scriptsize\setlength{\tabcolsep}{2pt}\begin{longtable}{' + ''.join('p{%.3f\\linewidth}' % w for _ in range(n)) + '}')
        out.append(r'\toprule ' + ' & '.join(r'\textbf{%s}' % esc(c) for c in rows[0] + [''] * (n - len(rows[0]))) + r'\\\midrule\endhead')
        for r in rows[1:]:
            out.append(' & '.join(esc(c) for c in r + [''] * (n - len(r))) + r'\\')
        out.append(r'\bottomrule\end{longtable}}')
        table.clear()

    for i, l in enumerate(lines):
        for a, b in fixes:
            l = l.replace(a, b)
        if l.startswith('|'):
            table.append(l)
            continue
        flush()
        if l.startswith('# '):
            if skip_title:
                continue
            out.append(r'\subsection*{%s}' % esc(l[2:]))
        elif l.startswith('## '):
            out.append(r'\subsection*{%s}' % esc(l[3:]))
        elif l.startswith('### '):
            out.append(r'\paragraph{%s}' % esc(l[4:]))
        elif l.strip() == '':
            out.append('')
        else:
            out.append(esc(l.lstrip('- ')) if l.startswith('- ') else esc(l))
    flush()
    return '\n'.join(out)


def full_table():
    rows = list(csv.DictReader(open(OO + '/tables/main_table.csv')))
    vci = {(r['row'], int(r['point'])): r for r in csv.DictReader(open(OO + '/tables/v1_video_ci.csv'))}
    for r in rows:
        k = (r['row'], int(r['point']))
        if not r['ci_lo'] and k in vci:
            r['ci_lo'], r['ci_hi'] = vci[k]['ci_lo'], vci[k]['ci_hi']
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault((r['row'], r['label']), {})[int(r['point'])] = r

    def cell(r, a, lo, hi):
        if r is None or not r.get(a):
            return '--'
        if r.get(lo):
            return '%.3f [%.3f, %.3f]' % (float(r[a]), float(r[lo]), float(r[hi]))
        return '%.3f' % float(r[a])

    o = [r'{\scriptsize\setlength{\tabcolsep}{2pt}\begin{longtable}{p{0.16\linewidth}p{0.13\linewidth}p{0.13\linewidth}p{0.13\linewidth}p{0.13\linewidth}p{0.13\linewidth}p{0.13\linewidth}}',
         r'\toprule\textbf{Row} & \textbf{moved +0} & \textbf{moved +2} & \textbf{moved +8} & \textbf{fell +0} & \textbf{fell +2} & \textbf{fell +8}\\\midrule\endhead']
    for (row, label), P in by.items():
        o.append(esc(label) + (r'$^\S$' if row in ('STEPB2M', 'L-PLATT', 'EGB-L_s0', 'CMR-L_s0') else '') + ' & ' + ' & '.join(cell(P.get(k), 'brier_moved', 'ci_lo', 'ci_hi') for k in (0, 2, 8)) + ' & ' +
                 ' & '.join(cell(P.get(k), 'brier_fell', 'ci_lo_f', 'ci_hi_f') for k in (0, 2, 8)) + r'\\')
    o.append(r'\midrule Read-out on real frames (moved only; same pins as the 3-seed video rows) & ' +
             ' & '.join('%.3f [%.3f, %.3f]' % (float(vci[('READOUT-REAL', k)]['brier_moved']), float(vci[('READOUT-REAL', k)]['ci_lo']), float(vci[('READOUT-REAL', k)]['ci_hi'])) for k in (0, 2, 8)) + r' & -- & -- & --\\')
    o.append(r'\bottomrule\end{longtable}}')
    o.append(r'\noindent $^\S$Possibly in-sample (uses STEPB2M; Sec.~\ref{sec:setup}).\par')
    o.append(r'\noindent Energy score (m) and outside-rate of the joint samples, seed 0: ' + '; '.join(
        '%s %s' % (esc(label), ', '.join('+%d: %.3f / %.3f' % (k, float(P[k]['energy_score']), float(P[k]['outside_rate'])) for k in (0, 2, 8) if P.get(k) and P[k].get('energy_score')))
        for (row, label), P in by.items() if any(P.get(k) and P[k].get('energy_score') for k in (0, 2, 8))) + '.')
    return '\n'.join(o)


def variants():
    c = collections.Counter(); q = collections.Counter()
    for l in open(OO + '/logs/method_variants.jsonl'):
        l = l.strip()
        if l:
            d = json.loads(l); c[d.get('method', '?')] += 1; q[d.get('method', '?')] += bool(d.get('quick'))
    o = [r'\begin{tabular}{lrrr}\toprule Method & logged evaluations & of which quick screens & full\\\midrule']
    for m in sorted(c):
        o.append('%s & %d & %d & %d\\\\' % (esc(m), c[m], q[m], c[m] - q[m]))
    o.append(r'\midrule Total & %d & %d & %d\\\bottomrule\end{tabular}' % (sum(c.values()), sum(q.values()), sum(c.values()) - sum(q.values())))
    return '\n'.join(o)


def ledger():
    srcs = [('/pscratch/sd/b/bobby/rfr_b/ledger.md', 'session B (account bobby)'),
            ('/global/cfs/cdirs/m4999/rfr_oov2_handoff/from_j/oov2/ledger.md', 'session J (account olduser)')]
    o = [r'{\scriptsize\setlength{\tabcolsep}{2pt}\begin{longtable}{p{0.1\linewidth}p{0.16\linewidth}p{0.09\linewidth}p{0.09\linewidth}p{0.07\linewidth}p{0.07\linewidth}p{0.36\linewidth}}',
         r'\toprule\textbf{job} & \textbf{name} & \textbf{QOS} & \textbf{elapsed} & \textbf{node-h} & \textbf{occup.} & \textbf{row / note}\\\midrule\endhead']
    tots = []
    for path, who in srcs:
        rows = [l for l in open(path) if re.match(r'^\| \d{8} ', l)]
        tot = 0.0
        o.append(r'\multicolumn{7}{l}{\textit{%s}}\\' % who)
        for l in rows:
            c = [x.strip() for x in l.strip().strip('|').split('|')]
            try:
                tot += float(c[6])
            except ValueError:
                pass
            row = (c[9] if len(c) > 9 else '').split(' — ')[0][:110]
            o.append(' & '.join(esc(x) for x in (c[0], c[1], c[2][:24], c[5][:12], c[6], c[7][:8], row)) + r'\\')
        o.append(r'\midrule Subtotal & & & & %.2f & & %s, oov2 study jobs listed in its ledger\\\midrule' % (tot, esc(who)))
        tots.append(tot)
    o.append(r'Total & & & & %.2f & & both accounts (earlier, pre-oov2 stages of the project not included)\\\bottomrule\end{longtable}}' % sum(tots))
    return '\n'.join(o), sum(tots)


ASCII = {'−': '-', '–': '-', '—': '--', '‘': "'", '’': "'", '“': '"', '”': '"', '≤': '<=',
         '≥': '>=', '→': '->', '×': 'x', '…': '...', '°': ' deg', '≈': '~', '±': '+/-', 'κ': 'kappa',
         '§': 'S', '≠': '!=', 'π': 'pi', 'ρ': 'rho', 'ε': 'eps', '↔': '<->', '·': '.', '′': "'",
         'é': 'e', ' ': ' ', '•': '*', '←': '<-', '↑': '^', '↓': 'v', '∞': 'inf', '∈': 'in'}


def verbatim(paths, start=0):
    import os
    o = []
    vd = OO + '/report/v1/verbatim'
    os.makedirs(vd, exist_ok=True)
    for i, (path, title) in enumerate(paths, start):
        t = open(path, encoding='utf-8').read()
        t = ''.join(ASCII.get(ch, ch if ord(ch) < 128 else '?') for ch in t)
        fn = '%s/v%02d.txt' % (vd, i)
        open(fn, 'w').write(t)
        o.append(r'\paragraph{%s} (verbatim copy of \texttt{%s}; non-ASCII symbols transliterated)' % (esc(title), esc(path.replace(OO + '/', ''))))
        o.append(r'\lstinputlisting{verbatim/v%02d.txt}' % i)
    return '\n'.join(o)


def split_bce():
    t = open(OO + '/report/appendix_BCE.md').read()
    parts = re.split(r'\n(?=## )', t)
    d = {}
    for p_ in parts:
        m = re.match(r'## ([A-Z])\.', p_)
        if m:
            d[m.group(1)] = p_
    return d


def body_table():
    rows = list(csv.DictReader(open(OO + '/tables/main_table.csv')))
    vci = {(r['row'], int(r['point'])): r for r in csv.DictReader(open(OO + '/tables/v1_video_ci.csv'))}
    rk = {r['row']: r for r in csv.DictReader(open(OO + '/tables/rank_14b_p0.csv')) if r['score'] == 'brier_all_object'}
    M = {(r['row'], int(r['point'])): r for r in rows}
    for k, r in vci.items():
        M.setdefault(k, {}).update({'brier_moved': r['brier_moved'], 'ci_lo': r['ci_lo'], 'ci_hi': r['ci_hi']})
    for name, src in (('V13-2S', 'VIDEO-1.3B_s0-1'), ('VIDEO-14B', 'VIDEO-14B_s0-1')):
        r = rk[src]; M[(name, 0)] = {'brier_moved': r['mean'], 'ci_lo': r['ci_lo'], 'ci_hi': r['ci_hi']}
    def c(row, k, a='brier_moved', lo='ci_lo', hi='ci_hi'):
        r = M.get((row, k))
        if not r or not r.get(a):
            return '--'
        if r.get(lo):
            return r'%.3f\,{\scriptsize[%.3f, %.3f]}' % (float(r[a]), float(r[lo]), float(r[hi]))
        return '%.3f' % float(r[a])
    def es(row, k):
        r = M.get((row, k)); return '%.3f' % float(r['energy_score']) if r and r.get('energy_score') else '--'
    spec = [('FROZEN', 'Persistence (FROZEN)'), ('CLIMRANK', 'Climatology (CLIMRANK)'), ('A0', 'Physics filter (A0)'),
            ('T-PLATT', 'A0 + Platt'), ('STEPB2M', r'Learned simulator (STEPB2M)$^\S$'), ('L-PLATT', r'STEPB2M + Platt$^\S$'), None,
            ('EGB-T_s0', 'EGB-T'), ('EGB-L_s0', r'EGB-L$^\S$'), ('CMR-T_s0', 'CMR-T'), ('CMR-L_s0', r'CMR-L$^\S$'),
            ('TSEL_s0', 'TSEL'), ('STACK_s0', 'STACK'), ('EGB-F_s0', 'EGB-F'), None,
            ('VIDEO', r'VACE-1.3B, 4 seeds$^\dagger$'), ('VIDEO-S012', r'VACE-1.3B, 3 seeds$^\dagger$'),
            ('LORA-OOV', r'LORA-OOV, 3 seeds$^\dagger$'), ('V13-2S', r'VACE-1.3B, 2 seeds$^\dagger$'),
            ('VIDEO-14B', r'VACE-14B, 2 seeds$^\dagger$'), ('READOUT-REAL', r'Read-out on real frames$^\dagger$'), None,
            ('ORACLE', r'ORACLE (sees outcome)$^\ddagger$')]
    o = [r'\begin{tabular}{@{}l@{\hspace{3pt}}c@{\hspace{3pt}}c@{\hspace{3pt}}c@{\hspace{3pt}}c@{\hspace{3pt}}c@{\hspace{3pt}}c@{}}\toprule',
         r' & \multicolumn{3}{c}{moved Brier} & fell Brier & \multicolumn{2}{c}{energy score (m)}\\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-7}',
         r'Row & +0 & +2 & +8 & +8 & +0 & +8\\\midrule']
    for sp in spec:
        if sp is None:
            o.append(r'\midrule'); continue
        row, lab = sp
        o.append('%s & %s & %s & %s & %s & %s & %s\\\\' % (lab, c(row, 0), c(row, 2), c(row, 8), c(row, 8, 'brier_fell', 'ci_lo_f', 'ci_hi_f'), es(row, 0), es(row, 8)))
    o.append(r'\bottomrule\end{tabular}')
    open(OO + '/report/v1/table_main.tex', 'w').write('\n'.join(o) + '\n')


SECT = ('STEPB2M', 'L-PLATT', 'EGB-L_s0', 'CMR-L_s0')


def rank_tables():
    rows = list(csv.DictReader(open(OO + '/tables/rank_reversal_ranks.csv')))
    o = [r'\noindent\textbf{Rankings with and without the possibly in-sample rows} (tables/rank\_reversal\_ranks.csv; rows using STEPB2M: '
         + ', '.join(esc(x) for x in SECT) + r'; video shown but not part of the pose ranking in the text).',
         r'{\scriptsize\setlength{\tabcolsep}{2pt}\begin{longtable}{p{0.05\linewidth}p{0.1\linewidth}p{0.42\linewidth}p{0.39\linewidth}}',
         r'\toprule\textbf{look} & \textbf{score} & \textbf{all rows (best first)} & \textbf{without STEPB2M rows}\\\midrule\endhead']
    for r in rows:
        items = [x.strip() for x in r['ranking_by_mean'].split('<')]
        names = [it.split()[0] for it in items]
        full = ', '.join('%d %s' % (i + 1, esc(n)) for i, n in enumerate(names))
        red = [n for n in names if n not in SECT]
        o.append('+%s & %s & %s & %s\\\\' % (r['point'], esc(r['score']), full, ', '.join('%d %s' % (i + 1, esc(n)) for i, n in enumerate(red))))
    o.append(r'\bottomrule\end{longtable}}')
    return '\n'.join(o)


def overfit_section():
    """Appendix I: the overfitting tests (overfit/results/*.json, tables/ovf_*.csv); nothing typed by hand."""
    import json, os
    R = OO + '/overfit/results/'
    ld = lambda n: json.load(open(R + n)) if os.path.exists(R + n) else None
    T1, T3 = ld('T1.json'), ld('T3.json')
    b = T1['b_layout']; c = T1['c_phash']
    o = [r'\subsection*{I. Does it overfit? Rules as written and full results}',
         r'\noindent Tests T1--T6 were designed, with thresholds, before any of them ran (design sent 2026-12-12 00:08 ET; verbatim below with its amendments). '
         r'T1, T2c and T3 use CPU only. T2, T2b, T4c, T5 and T6 need GPU jobs; a test that had not finished when this PDF was built is marked ``running'' and has no number.',
         r'\input{fig_overfit_block.tex}',
         r'\paragraph{T1 leakage audit.} Verdict by the written rule: \textbf{%s}.' % esc(T1['verdict']),
         r'{\scriptsize\begin{longtable}{p{0.62\linewidth}p{0.3\linewidth}}\toprule\textbf{quantity} & \textbf{value}\\\midrule\endhead']
    ids = T1['a_ids']
    rows = [('recordings audited (TRAIN, 5 layout folds)', '%d' % T1['n_recordings']),
            ('recording ids shared between an adapter\'s training list and its held-out fold, the T2 draws, the T6 subsets, or with the TEST id list', '%d' % ids['n_shared']),
            ('pairs with every pin of the smaller layout within 10 mm (ids ignored, Hungarian on x-y)', '%d, all inside one fold' % len(b['same_place_pairs']) if b['cross_fold_same_place'] == 0 else '%d, %d across folds' % (len(b['same_place_pairs']), b['cross_fold_same_place'])),
            ('closest layout in another fold, worst pin: minimum / 5th percentile / median (any pin count)', '%.1f / %.1f / %.1f mm' % (b['closest_cross_fold_worst_pin_mm']['min'], b['closest_cross_fold_worst_pin_mm']['q05'], b['closest_cross_fold_worst_pin_mm']['median'])),
            ('the same, pairs with equal pin count only', '%.1f / %.1f / %.1f mm' % (b['closest_cross_fold_worst_pin_mm_equal_count']['min'], b['closest_cross_fold_worst_pin_mm_equal_count']['q05'], b['closest_cross_fold_worst_pin_mm_equal_count']['median'])),
            ('recordings with a layout in another fold within 15 mm / 20 mm at the worst pin (any pin count)', '%d / %d of %d' % (b['closest_cross_fold_worst_pin_mm']['n_below_15'], b['closest_cross_fold_worst_pin_mm']['n_below_20'], T1['n_recordings'])),
            ('the same, equal pin count only', '%d / %d of %d' % (b['closest_cross_fold_worst_pin_mm_equal_count']['n_below_15'], b['closest_cross_fold_worst_pin_mm_equal_count']['n_below_20'], T1['n_recordings'])),
            ('pin-region crops hashed (64-bit DCT pHash; 4 cameras)', '%d' % c['hashed']),
            ('cross-fold crop pairs with Hamming distance $\\le$ 4 / confirmed as same place in 3D', '%d / %d' % (c['flagged_cross_fold'], c['confirmed'])),
            ('pins never annotated (left out of their layout)', '%d' % sum(len(v) for v in b['pins_never_valid'].values())),
            ('recordings whose first-contact frame is not stated (first annotated frame used)', '%d' % len(b['n_contact_frame_unknown_or_later']))]
    o += ['%s & %s\\\\' % (esc(k) if '$' not in k else k, esc(v)) for k, v in rows] + [r'\bottomrule\end{longtable}}',
          r'\noindent Not covered: dev against TEST frames (TEST stays sealed; ids only were compared).']
    o.append(r'\paragraph{T2c small fits.} OUT: the frozen cross-fit (the recording\'s fold was not in the fit). IN: mean over the four fits that contained it. Per-recording all-pin moved Brier, 126 recordings; rule: OVERFIT if OUT $-$ IN $>$ +0.01 with the CI above 0. Rows marked $^\S$ use STEPB2M.'.replace("\\'", "'"))
    o.append(r'{\scriptsize\begin{longtable}{lrrrrl}\toprule\textbf{row} & \textbf{look} & \textbf{OUT} & \textbf{IN} & \textbf{OUT $-$ IN [95\,\% CI]} & \textbf{verdict}\\\midrule\endhead')
    for r in csv.DictReader(open(OO + '/tables/ovf_t2c.csv')):
        o.append('%s%s & +%s & %s & %s & %s [%s, %s] & %s\\\\' % (esc(r['row']), r'$^\S$' if r['row'] == 'L-PLATT' else '', r['point'], r['mean_out'], r['mean_in'], r['out_minus_in'], r['lo'], r['hi'],
                                                           'OVERFIT' if r['overfit'] == 'True' else 'no overfit'))
    o.append(r'\bottomrule\end{longtable}}')
    o.append(r'\paragraph{T3 nearest-neighbour copy.} Neighbours come from the dev recordings of the other folds; distance uses inputs only (pin layout at the first seen frame, ball position and velocity at the last). $k=1$ is the rule\'s copy; $k=5$ averages five neighbours. ``Beats'' means row $-$ copy has its CI below 0. Same 1,007 pins per look for every row.'.replace("\\'", "'"))
    o.append(r'{\scriptsize\begin{longtable}{llrrrl}\toprule\textbf{look} & \textbf{row} & \textbf{row} & \textbf{copy} & \textbf{row $-$ copy [95\,\% CI]} & \textbf{beats the copy}\\\midrule\endhead')
    names = dict(LORA_OOV='LORA-OOV', BASE_VACE='plain VACE-1.3B', READOUT_REAL='read-out on real frames', FROZEN='FROZEN', A0='A0', T_PLATT='A0 + Platt')
    for kk in ('1', '5'):
        o.append(r'\multicolumn{6}{l}{\emph{$k = %s$}}\\' % kk)
        for r in csv.DictReader(open(OO + '/tables/ovf_t3.csv')):
            if r['pinset'] == 'lora_pins' and r['k'] == kk:
                o.append('+%s & %s & %s & %s & %s [%s, %s] & %s\\\\' % (r['point'], esc(names[r['row']]), r['mean_row'], r['mean_copy'], r['diff'], r['lo'], r['hi'], 'yes' if r['clearly_beats_copy'] == 'True' else 'no'))
    o.append(r'\bottomrule\end{longtable}}')
    o.append(r'\paragraph{T3b memorisation signature.} On pins where the $k=1$ copy is wrong, the share of adapter calls equal to the copy minus the same share for the plain model; rule: MEMORISING if $>$ +0.10 with the CI above 0. The last column leaves out pins without a matched neighbour pin (their copy is a rate, never equal to the outcome); it was added after the first output, on review, and is labelled post hoc.')
    o.append(r'{\scriptsize\begin{longtable}{lrrrll}\toprule\textbf{look} & \textbf{pins, copy wrong} & \textbf{adapter} & \textbf{plain} & \textbf{difference [95\,\% CI]} & \textbf{matched pins only (post hoc)}\\\midrule\endhead')
    for k, v in T3['points'].items():
        t = v['T3b']; m = v['T3b_matched_only_post_hoc']
        o.append('%s & %d & %.3f & %.3f & %+.3f [%+.3f, %+.3f] & %+.3f [%+.3f, %+.3f] (%d pins)\\\\' % (k, t['pins_copy_wrong'], t['lora_agree'], t['base_agree'], t['diff'], t['lo'], t['hi'], m['diff'], m['lo'], m['hi'], m['pins']))
    o.append(r'\bottomrule\end{longtable}}')
    gpu = [(n, ld(n + '.json')) for n in ('T2', 'T2b', 'T4c', 'T5', 'T6')]
    o.append(r'\paragraph{GPU tests (T2, T2b, T4c, T5, T6).} ' + ' '.join('%s: %s.' % (n, esc(str(d.get('verdict'))) if d else 'running') for n, d in gpu))
    return '\n'.join(o)


def main():
    import tempfile, os
    A = md_to_tex(OO + '/report/appendix_A_rules.md', fixes=(
        ('| VACE-14B full +0 row | report/w14b_full_p0_rule.md | 2026-12-10 06:31, before the remaining 94 recordings | [pending] |',
         '| VACE-14B full +0 row | report/w14b_full_p0_rule.md | 2026-12-10 06:31, before the remaining 94 recordings | done 2026-12-10 09:47: recall 0.703 vs real-frame read-out 0.782; all-pin moved Brier last of ten +0 rows (decision_B.md) |'),
        ('Variants tried per method: Appendix D.', 'Variants tried per method: Appendix F. The rule texts follow the table verbatim (A.1-A.6).')))
    bce = split_bce()

    def part(letter):
        fd, fn = tempfile.mkstemp(suffix='.md', dir='/tmp/claude-115815/s/063536345239/scratchpad'); os.close(fd)
        open(fn, 'w').write(bce[letter]); r = md_to_tex(fn, skip_title=False); os.remove(fn); return r
    L, tot = ledger()
    V = verbatim([(OO + '/RULES_MERGED.md', 'A.1 Gates, findings F1/F2/C and the method win rule'),
                  (OO + '/METHOD_RULES.md', 'A.2 Repairs M1-M4 (CMR, TSEL, GVID, STACK), with their recorded results'),
                  (OO + '/methods/c_fixegb.md', 'A.3 Repair M5 (EGB-F)'),
                  (OO + '/methods/d_lora.md', 'A.4 Method d (LORA-OOV), with amendments A1-A7'),
                  (OO + '/report/audit_f1p8_rule.md', 'A.5 Blind audit rule (+8 video calls)'),
                  (OO + '/cube/PROTOCOL.md', 'A.6 cube\\_stacks protocol')])
    s = [r'\section*{Appendix}', r'\addcontentsline{toc}{section}{Appendix}',
         r'\subsection*{A. Rules as written, and when}', A, V,
         part('B'), part('C'),
         r'\subsection*{D. Full table (dev set, 126 recordings; 95\,\% bootstrap CI over recordings)}', full_table(), rank_tables(),
         part('E'),
         r'\subsection*{F. Variant counts (every evaluation logged, logs/method\_variants.jsonl)}', variants(),
         r'\noindent M6 LORA-OOV has two logged evaluations of one variant (V1): the pilot on fold 0, then all five folds.',
         r'\subsection*{G. Compute ledger (GPU node-hours, account m4999\_g)}', L,
         r'\subsection*{H. Failure cases}', r'See Fig.~\ref{fig:fail}.',
         overfit_section(),
         verbatim([(OO + '/overfit/STEP1_DESIGN.md', 'I.1 Design, thresholds and amendments of the overfitting tests')], start=6)]
    open(OUT, 'w').write('\n'.join(s) + '\n')
    body_table()
    print('wrote', OUT, 'ledger total %.2f' % tot)


if __name__ == '__main__':
    main()
