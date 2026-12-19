"""Build report/latex/paper_8p.tex (+ PDF) from report/paper_8p.md and tables/main_table.csv.

The markdown is the single source of text; this script only converts it and places the floats.
Usage: python3 code/build_paper_tex.py   (then pdflatex in report/latex)
"""
import csv, os, re, shutil

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
SRC = f'{OO}/report/paper_8p.md'
OUT = f'{OO}/report/latex'
os.makedirs(OUT, exist_ok=True)
for f in ['figp_fig1', 'figp_rank', 'figp_lora', 'figp_mech', 'fig_failures']:
    shutil.copy(f'{OO}/report/{f}.pdf', f'{OUT}/{f}.pdf')


def esc(t):
    """Escape plain text; keep $...$ math segments."""
    parts = re.split(r'(\$[^$]+\$)', t)
    out = []
    for p in parts:
        if p.startswith('$') and p.endswith('$') and len(p) > 1:
            out.append(p)
            continue
        p = p.replace('\\', r'\textbackslash{}')
        for a, b in [('&', r'\&'), ('%', r'\%'), ('#', r'\#'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}'),
                     ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}')]:
            p = p.replace(a, b)
        p = p.replace('->', r'$\rightarrow$').replace('>=', r'$\geq$').replace('<=', r'$\leq$')
        p = re.sub(r'(?<![A-Za-z0-9])-(?=\d)', r'\\textminus{}', p)   # minus sign before a number
        p = re.sub(r'(?<![A-Za-z0-9])\+(?=\d)', '+', p)
        p = re.sub(r'"([^"]+)"', r"``\1''", p)
        p = p.replace(' x ', r' $\times$ ')
        p = p.replace(' - ', r' $-$ ')
        out.append(p)
    return ''.join(out)


def f3(x):
    return '--' if x in ('', None) else f'{float(x):.3f}'


def table1():
    rows = {}
    for r in csv.DictReader(open(f'{OO}/tables/main_table.csv')):
        rows[(r['row'], int(r['point']))] = r
    for r in csv.DictReader(open(f'{OO}/tables/rank_14b_p0.csv')):
        if r['score'] == 'brier_all_object' and r['row'] == 'VIDEO-1.3B_s0-1':
            rows[('VIDEO-13B-S01', 0)] = {'brier_moved': r['mean'], 'brier_fell': '', 'energy_score': ''}
        if r['score'] == 'brier_all_object' and r['row'] == 'VIDEO-14B_s0-1':
            assert abs(float(r['mean']) - float(rows[('VIDEO-14B', 0)]['brier_moved'])) < 1e-3, '14B mismatch'
    order = [('FROZEN', 'Persistence (FROZEN)'), ('CLIMRANK', 'Climatology (CLIMRANK)'), ('A0', 'Physics filter (A0)'),
             ('T-PLATT', 'A0 + Platt'), ('STEPB2M', 'Learned simulator (STEPB2M)'), ('L-PLATT', 'STEPB2M + Platt'),
             ('EGB-T_s0', 'EGB-T'), ('EGB-L_s0', 'EGB-L'), ('CMR-T_s0', 'CMR-T'), ('CMR-L_s0', 'CMR-L'),
             ('TSEL_s0', 'TSEL'), ('STACK_s0', 'STACK'), ('EGB-F_s0', 'EGB-F'),
             ('VIDEO', 'VACE-1.3B video (4 seeds)$^\\dagger$'), ('VIDEO-13B-S01', 'VACE-1.3B video (2 seeds)$^\\dagger$'),
             ('VIDEO-14B', 'VACE-14B video (2 seeds)$^\\dagger$'),
             ('VIDEO-S012', 'VACE-1.3B video (3 seeds)$^\\dagger$'), ('LORA-OOV', 'LORA-OOV (3 seeds)$^\\dagger$'),
             ('ORACLE', 'ORACLE (sees the outcome)$^\\ddagger$')]
    L = [r'\begin{table*}[t]\centering\small',
         r'\caption{Dev set (126 recordings), exploratory. Brier score for moved and fell, and energy score (m) of the joint '
         r'samples, at the three look lengths (lower is better). Repair rows: sampling seed 0 (the win rules required all three seeds). '
         r'$^\dagger$Video rows: moved only, through the frame read-out (its own moved Brier on the real return frames is '
         r'0.180); compare video rows only with each other and at equal seed counts (14B with the 2-seed 1.3B row, '
         r'LORA-OOV with the 3-seed row), not with the pose rows. $^\ddagger$Background only. '
         r'Sources: tables/main\_table.csv; 2-seed rows tables/rank\_14b\_p0.csv.}\label{tab:main}',
         r'\begin{tabular}{lccccccccc}\toprule',
         r' & \multicolumn{3}{c}{moved Brier} & \multicolumn{3}{c}{fell Brier} & \multicolumn{3}{c}{energy score (m)}\\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
         r'Row & +0 & +2 & +8 & +0 & +2 & +8 & +0 & +2 & +8\\\midrule']
    for key, lab in order:
        cells = []
        for col in ['brier_moved', 'brier_fell', 'energy_score']:
            for pt in (0, 2, 8):
                r = rows.get((key, pt))
                cells.append(f3(r[col]) if r else '--')
        if key in ('EGB-T_s0', 'VIDEO', 'ORACLE'):
            L.append(r'\midrule')
        L.append(lab + ' & ' + ' & '.join(cells) + r'\\')
    L += [r'\bottomrule\end{tabular}\end{table*}']
    return '\n'.join(L)


def table2(lines):
    rows = [[c.strip() for c in l.strip().strip('|').split('|')] for l in lines if not re.match(r'^\|\s*-', l)]
    L = [r'\begin{table*}[t]\centering\footnotesize',
         r'\caption{The seven repairs (dev set, exploratory). Each rule was written before its test. Failing clauses as '
         r'recorded in the decision files; CIs: 95\,\% paired bootstrap over recordings. Definitions: Appendix F.}'
         r'\label{tab:repairs}',
         r'\begin{tabular}{p{0.11\textwidth}p{0.06\textwidth}p{0.43\textwidth}p{0.3\textwidth}}\toprule']
    L.append(' & '.join(r'\textbf{' + esc(c) + '}' for c in rows[0]) + r'\\\midrule')
    for r in rows[1:]:
        L.append(' & '.join(esc(c) for c in r) + r'\\')
    L += [r'\bottomrule\end{tabular}\end{table*}']
    return '\n'.join(L)


FIG = {
    'fig1': r'''\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{figp_fig1.pdf}
\caption{Protocol and overview (dev set, exploratory). (a) The camera sees a window of 3, 5 or 11 frames ending at
$t_\mathrm{turn}$+0, +2 or +8, is away, and returns; every pin is scored. (b) Mean predicted $p(\mathrm{moved})$
against the real rate: (b1) at +8 by what was seen, (b2) at +0 by what happened. For the video, $p$ is the share of
four seeds the frame read-out calls moved; compare it with the same read-out on the real frames (grey). (c) Brier
score along the look (all pins). 95\,\% bootstrap CIs over recordings.}\label{fig:overview}\end{figure*}''',
    'fig_rank': r'''\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{figp_rank.pdf}
\caption{(a) What each score rewards (the proposition). (b) Ranks of the nine pose rows at +8 (moved) under a
movers-only, a stayed-only and the all-object Brier; the video is left out of the ranking. (c) At +0, the share of
really-moved and of stayed pins the read-out calls moved, and the all-pin moved Brier, for VACE-1.3B, VACE-14B and
the read-out on the real frames (126 recordings, seeds 0--1; a pin is called moved when either seed shows it).}
\label{fig:rank}\end{figure*}''',
    'fig_lora': r'''\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{figp_lora.pdf}
\caption{LORA-OOV. (a) Five adapters, each trained on four layout folds and generating the fifth. (b) Share of
really-moved (plain bars) and of stayed pins (hatched) the read-out calls moved, plain against fine-tuned video (per
recording; seeds 0--2, a pin called moved when two of its three seeds are); dashed: the read-out on the real frames.
(c) All-pin moved Brier of the plain and fine-tuned video and of the strongest pose baseline (A0 + Platt at +0 and +2,
persistence at +8). (d) LoRA $-$ plain all-pin moved Brier with its 95\,\% CI; dotted: the $-0.01$ margin of the win
rule at +8.}
\label{fig:lora}\end{figure*}''',
    'fig2_mechanism': r'''\begin{figure*}[t]\centering\includegraphics[width=\textwidth]{figp_mech.pdf}
\caption{Mechanism test at +8 (survivors). (a) Predicted minus real move rate for the teacher A0 and its variants
(dashed: half of A0's over-prediction, the bar a variant must reach). (b) Variant $-$ A0, paired by recording.
(c) Movers' moved Brier, variant $-$ A0 (must stay below +0.01). Only the fixed-pin model passes. Grey: ORACLE
(background only) and the learned simulator, for reference.}\label{fig:mech}\end{figure*}''',
    'fig_failures': r'''\begin{figure*}[p]\centering\includegraphics[width=0.8\textwidth]{fig_failures.pdf}
\caption{Failure cases (1)--(4), each the median-loss recording of its type, and a control (5) where every row is
right (selection rule written before any panel was drawn). Columns: real return frame, video seed 0, one A0 member, one learned-simulator (or EGB-L) member, top-down.
Grey circle: pose at $t_\mathrm{turn}$; black $\times$: real pose at return; the member's pose is red if moved, blue
if not; triangle if fallen, square if upright.}\label{fig:fail}\end{figure*}''',
}
# float -> the paragraph (by its first words) after which it is placed
ANCHOR = {'We make this concrete on GS Physics': 'fig1', 'Rank reversal on real data': 'fig_rank',
          'How it is judged (written before training': 'fig_lora', 'Table 1 gives the main rows': 'TABLE1',
          'Mechanism (Fig. fig2_mechanism)': 'fig2_mechanism'}
APPENDIX_FLOATS = ['fig_failures']   # placed after the Appendix heading, outside the 8 pages
REF = {'Fig. fig_rank': r'Fig.~\ref{fig:rank}', 'Fig. fig_lora': r'Fig.~\ref{fig:lora}',
       'Fig. fig2_mechanism': r'Fig.~\ref{fig:mech}', 'Fig. fig_failures': r'Fig.~\ref{fig:fail}',
       'Table 2': r'Table~\ref{tab:repairs}', 'Table 1': r'Table~\ref{tab:main}'}


HEADS = ('Data', 'Rows', 'Setup', 'Scores', 'Proposition', 'Rank reversal', 'What we train', 'How it is judged', 'Win rule',
         'Repairs', 'Contributions', 'Over-animation', 'The video model, through', 'A larger video model', 'LORA-OOV.',
         'A second scene type', 'Where the over-animation', 'Mechanism', 'Calibrated marginals', 'Failure cases')


def split_head(text):
    """Run-in head = text up to the first '. ' or ': ' outside parentheses, for whitelisted openings."""
    if not text.startswith(HEADS):
        return '', text
    depth = 0
    for i, ch in enumerate(text):
        depth += ch == '('
        depth -= ch == ')'
        if depth == 0 and ch in '.:' and text[i + 1:i + 2] == ' ':
            return text[:i + 1], text[i + 2:]
    return '', text


def conv(t):
    t = esc(t)
    for k, v in REF.items():
        t = t.replace(esc(k), v)
    return t.replace('report/main\\_table.md', r'Table~\ref{tab:main}')


def para(text):
    head, rest = split_head(text)
    return (r'\textbf{' + conv(head) + '} ' if head else '') + conv(rest)


def main():
    md = open(SRC).read().split('\n')
    title = md[0].lstrip('# ').strip()
    secs, cur = [], None
    for l in md[1:]:
        if l.startswith('## '):
            cur = [l[3:].strip(), []]
            secs.append(cur)
        elif cur is not None:
            cur[1].append(l)
    body = []
    abstract = ''
    placed = set()
    for name, lines in secs:
        blocks, buf = [], []
        for l in lines + ['']:
            if l.strip() == '':
                if buf:
                    blocks.append(buf)
                buf = []
            else:
                buf.append(l)
        if name == 'Abstract':
            abstract = esc(' '.join(' '.join(b) for b in blocks))
            continue
        if name.startswith('Appendix'):
            body.append(r'\FloatBarrier\section*{Appendix}' + '\n' + esc(' '.join(' '.join(b) for b in blocks)))
            for f in APPENDIX_FLOATS:
                body.append(FIG[f])
            continue
        if name == 'References':
            items = [l[2:] for b in blocks for l in b if l.startswith('- ')]
            note = [l for b in blocks for l in b if not l.startswith('- ')]
            body.append(r'{\small\section*{References}' + '\n' + '\n'.join(
                r'\noindent\hangindent=1em ' + esc(i) + r'\par' for i in items) + '\n' + esc(' '.join(note)) + '}')
            continue
        m = re.match(r'^(\d+)\s+(.*)$', name)
        body.append(r'\section{' + esc(m.group(2) if m else name) + '}')
        for b in blocks:
            if b[0].startswith('|'):
                body.append(table2(b))
                continue
            text = ' '.join(x.strip() for x in b)
            body.append(para(text))
            for k, f in ANCHOR.items():
                if text.startswith(k):
                    body.append(table1() if f == 'TABLE1' else FIG[f])
                    placed.add(f)
    tex = r'''\documentclass[10pt,twocolumn,letterpaper]{article}
\usepackage[T1]{fontenc}\usepackage{textcomp}\usepackage{times}\usepackage{microtype}
\usepackage[letterpaper,textwidth=6.875in,textheight=8.875in,top=1in,columnsep=0.3125in]{geometry}
\usepackage{graphicx,booktabs,amsmath,amssymb,placeins}\usepackage[font=small,labelfont=bf]{caption}
\setlength{\parskip}{0pt}\setlength{\parindent}{1em}
\renewcommand{\topfraction}{0.9}\renewcommand{\dbltopfraction}{0.9}\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.85}\renewcommand{\dblfloatpagefraction}{0.85}
\setcounter{topnumber}{3}\setcounter{dbltopnumber}{3}\setcounter{totalnumber}{4}
\title{''' + esc(title) + r'''}
\author{Draft (dev set only; all verdicts exploratory; TEST pending)}\date{}
\begin{document}\maketitle
\begin{abstract}''' + abstract + r'''\end{abstract}
''' + '\n\n'.join(body) + '\n\\end{document}\n'
    missing = set(ANCHOR.values()) - placed
    assert not missing, f'floats not placed (anchor text changed?): {sorted(missing)}'
    assert '|' not in ''.join(b for b in body if not b.startswith(r'\begin{table')), 'unconverted markdown table'
    open(f'{OUT}/paper_8p.tex', 'w').write(tex)
    print('wrote', f'{OUT}/paper_8p.tex', len(tex), 'chars')


if __name__ == '__main__':
    main()
