#!/usr/bin/env python3
r"""report2_numbers.py (card W19a, Dec 18 2026): every result number of the rewritten report (oov2/report2) as one macro.

Reads only VERIFIED tables:
  tables/postfix/R1_which_objects_fall.csv, R2_coverage.csv, R3_looks_real_stays_honest.csv, ablations.csv   (C67, V33/V34)
  tables/night/test_rows.csv, test_coverage.csv                                                            (C71 D, V42)
  tables/night/e1_coverage_at_k.csv, e1_control.csv                                                        (C71 A, V40)
  tables/night/e3_audit_postfix.csv (rows 'postfix', pooled and per labeller)                              (C71 C, V41)
  tables/cube2_state_rows.csv and cube/port2/score.json (cube development part, state level)              (C68, V34)
  report2/common/numbers.tex (old, checked macros) for the fixed constants of the method (particles, K, folds, look frames)
  decision.md (regex) for the number of sealed recordings drawn (80) and the one count used to resolve a rounding tie.
  Card W19c adds: tables/k2b_resolution.csv, k2b_joint.csv, k1b_ranker.csv, k1_cube_support.csv, k2_resolution.csv (exploratory
  checks C74/C74a/C75, verifiers V_K1, V_K1b, V_K2b, V_K2), test_run/hypotheses/TEST_hypotheses.csv row EX6 (first-seed base F
  on test, derived from counts), decision.md (number of sealed cube recordings).
Writes report2/common/numbers2.tex (macros \Q...) and tables/night/report2_numbers_provenance.csv (macro, value, file, row, column).

Rounding: two decimals, half up, applied to the EXACT value where counts exist (k/n rebuilt from the 4-decimal cell and its
denominator), so a 4-decimal cell that ends in ...50 is never rounded blindly; ties that counts cannot resolve are listed.

  python report2_numbers.py           write numbers2.tex and the provenance csv
  python report2_numbers.py --check   re-derive every macro; fail if numbers2.tex differs, or if body.tex / abstract.tex hold
                                      a hand-typed number (only allow-listed names such as VACE-1.3B pass), or a \Q macro
                                      is used that does not exist.
"""
import csv
import json
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction

import pandas as pd
from scipy.stats import norm

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
OUT = OO + '/report2/common/numbers2.tex'
PROV = OO + '/tables/night/report2_numbers_provenance.csv'
SCAN = [OO + '/report2/common/body.tex', OO + '/report2/common/abstract.tex', OO + '/report2/common/teaser.tex']
R1 = 'tables/postfix/R1_which_objects_fall.csv'
R2 = 'tables/postfix/R2_coverage.csv'
AB = 'tables/postfix/ablations.csv'
TR = 'tables/night/test_rows.csv'
TC = 'tables/night/test_coverage.csv'
E1K = 'tables/night/e1_coverage_at_k.csv'
E3 = 'tables/night/e3_audit_postfix.csv'
CUBE = 'tables/cube2_state_rows.csv'
CUBEJ = 'cube/port2/score.json'
OLDN = 'report2/common/numbers.tex'
DEC = 'decision.md'
# card W19c (exploratory checks of Dec 18; finished test outputs allowed by the card's exception)
K2B = 'tables/k2b_resolution.csv'
K2J = 'tables/k2b_joint.csv'
K1B = 'tables/k1b_ranker.csv'
K1C = 'tables/k1_cube_support.csv'
K2O = 'tables/k2_resolution.csv'
TH = 'test_run/hypotheses/TEST_hypotheses.csv'

REG = []          # dicts: name, value, file, row, column, raw, note
TIES = []
_CACHE = {}


def load(f):
    if f not in _CACHE:
        if f == K2J:
            # card W19c: two rows of this table carry an unquoted comma in the last column ('reported, not the verdict');
            # read it with csv.reader and join any extra fields into the last column (one physical line per row)
            with open(OO + '/' + f, newline='') as fh:
                rows = list(csv.reader(fh))
            head = rows[0]
            body = [r[:len(head) - 1] + [','.join(r[len(head) - 1:])] for r in rows[1:]]
            _CACHE[f] = pd.DataFrame(body, columns=head, dtype=str)
        else:
            _CACHE[f] = pd.read_csv(OO + '/' + f, dtype=str, keep_default_na=False)
    return _CACHE[f]


def pick(f, **kw):
    """exactly one row of csv f where every column equals the given string; returns (row, file line number)."""
    d = load(f)
    m = pd.Series(True, index=d.index)
    for k, v in kw.items():
        m &= d[k] == v
    hit = d[m]
    assert len(hit) == 1, '%s %s: %d rows' % (f, kw, len(hit))
    i = hit.index[0]
    return hit.iloc[0], i + 2, ';'.join('%s=%s' % kv for kv in kw.items())


def rnd(raw, n=None, places=2, exact=None, label=''):
    """round the cell text raw to `places` decimals, half up. If raw sits exactly on a tie at 4 decimals, use the exact
    value: k/n from the denominator n, or the callable `exact`. Returns a Decimal."""
    r = Decimal(raw)
    q = Decimal(1).scaleb(-places)
    digits = abs(r).quantize(Decimal('0.0001'))
    tail = int((digits * 10000) % 100)        # last two of four decimals
    tie = places == 2 and tail == 50
    val = r
    if tie:
        ex = None
        if n:
            k = round(Fraction(raw) * n)
            fr = Fraction(k, n)
            if abs(fr - Fraction(raw)) <= Fraction(1, 20000):
                ex = Decimal(fr.numerator) / Decimal(fr.denominator)
        elif exact is not None:
            ex = Decimal(repr(float(exact())))
        if ex is None:
            TIES.append('%s: %s unresolved (rounded half up)' % (label, raw))
        else:
            TIES.append('%s: %s resolved from counts -> %s' % (label, raw, ex))
            val = ex
    return val.quantize(q, rounding=ROUND_HALF_UP)


def fmt(d, sign=False):
    s = '%s' % abs(d)
    if d < 0:
        return '\\ensuremath{-}' + s
    if sign and d > 0:
        return '\\ensuremath{+}' + s
    if sign and d == 0:
        return s
    return s


def add(name, value, f, row, col, raw, note=''):
    assert re.fullmatch(r'Q[A-Za-z]+', name), name
    assert name not in [e['name'] for e in REG], 'duplicate ' + name
    REG.append(dict(name=name, value=value, file=f, row=row, column=col, raw=raw, note=note))


def num(name, f, col, n=None, sign=False, exact=None, places=2, note='', **kw):
    row, line, desc = pick(f, **kw)
    raw = row[col]
    nn = int(row[n]) if isinstance(n, str) else n
    d = rnd(raw, nn, places, exact, '%s (%s %s)' % (name, f, desc))
    add(name, fmt(d, sign), f, 'line %d [%s]' % (line, desc), col, raw, note)
    return d


def ci(name, f, cols, n=None, sign=False, **kw):
    """value [lo, hi] as three macros: name, nameLo, nameHi and one combined nameCI = 'v [lo, hi]'."""
    a, b, c = cols
    v = num(name, f, a, n, sign, **kw)
    lo = num(name + 'Lo', f, b, n, False, **kw)
    hi = num(name + 'Hi', f, c, n, False, **kw)
    add(name + 'CI', '%s [%s, %s]' % (fmt(v, sign), fmt(lo), fmt(hi)), f, 'see %s, %sLo, %sHi' % (name, name, name),
        '%s,%s,%s' % cols, '', 'combined cell')


def pct(name, f, col, n=None, **kw):
    row, line, desc = pick(f, **kw)
    raw = row[col]
    nn = int(row[n]) if isinstance(n, str) else n
    val = Decimal(raw) * 100
    if nn:
        k = round(Fraction(raw) * nn)
        if abs(Fraction(k, nn) - Fraction(raw)) <= Fraction(1, 20000):
            val = Decimal(k * 100) / Decimal(nn)
    add(name, '%s' % val.quantize(Decimal(1), rounding=ROUND_HALF_UP), f, 'line %d [%s]' % (line, desc), col, raw,
        'whole percent')


def old_const(name, oldname):
    txt = open(OO + '/' + OLDN).read()
    m = re.search(r'\\newcommand\{\\%s\}\{([^}]*)\}' % oldname, txt)
    assert m, oldname
    add(name, m.group(1), OLDN, 'macro \\' + oldname, 'value', m.group(1), 'fixed constant of the method, checked by report_numbers.py')


def dprime_exact(h_k, n_m, f_k, n_s):
    return lambda: norm.ppf((h_k + .5) / (n_m + 1)) - norm.ppf((f_k + .5) / (n_s + 1))


def d_exact_from_row(f, **kw):
    """exact d' of a single-sample row from its counts (log-linear correction), for tie resolution."""
    row, _, _ = pick(f, **kw)
    nm, ns = int(row['n_moved']), int(row['n_stayed'])
    hk, fk = round(float(row['H3']) * nm), round(float(row['F3']) * ns)
    return dprime_exact(hk, nm, fk, ns)


# ------------------------------------------------------------------------------------------------ registry
def build():
    REG.clear(); TIES.clear()
    # constants of the method and the data
    for n, o in (('QParticles', 'nParticles'), ('QK', 'nK'), ('QFolds', 'nFolds'), ('QLookShort', 'nLookShort'),
                 ('QLookLong', 'nLookMid'), ('QMovedCm', 'nMovedDispCm'), ('QTiltDeg', 'nFellTiltDeg'), ('QCiPct', 'nCiPct'),
                 ('QBoot', 'nBootResamples')):
        old_const(n, o)
    row, line, desc = pick(R1, point='+0', group='ALL126', row='METHOD')
    for n, c in (('QDevRec', 'n_rec'), ('QDevMoved', 'n_moved'), ('QDevStayed', 'n_stayed')):
        add(n, row[c], R1, 'line %d [%s]' % (line, desc), c, row[c])
    add('QDevPins', '{:,}'.format(int(row['n_objects'])), R1, 'line %d [%s]' % (line, desc), 'n_objects', row['n_objects'])
    row, line, desc = pick(TR, point='+0', group='ALL47', row='METHOD')
    for n, c in (('QTestRec', 'n_rec'), ('QTestPins', 'n_objects'), ('QTestMoved', 'n_moved'), ('QTestStayed', 'n_stayed')):
        add(n, row[c], TR, 'line %d [%s]' % (line, desc), c, row[c])
    txt = open(OO + '/' + DEC).read()
    m = re.search(r'N = (\d+) of (\d+) eligible', txt)
    ln = txt[:m.start()].count('\n') + 1
    assert m.group(1) == row['n_rec']
    add('QTestDrawn', m.group(2), DEC, 'line %d (C67j)' % ln, 'regex "N = (\\d+) of (\\d+) eligible" group 2', m.group(2))

    # ---- Table 1 and the text: per-pin H, F, d' (development ALL126 from R1; test ALL47 from test_rows)
    T1 = (('Real', 'REAL'), ('Base', 'BASE'), ('Tuned', 'LORA_D'), ('Big', 'VACE14B'), ('Ltx', 'LTXV4'), ('Copy', 'FROZEN_VIDEO'),
          ('Phys', 'NAIVE'), ('Ours', 'METHOD'), ('PromptOne', 'P1'))
    for tag, r in T1:
        for split, f, grp in (('Dev', R1, 'ALL126'), ('Test', TR, 'ALL47')):
            for pt, pn in (('+0', ''), ('+2', 'Long')):
                kw = dict(point=pt, group=grp, row=r)
                row, _, _ = pick(f, **kw)
                seeds = row['seeds_K'] if f == R1 else row['samples']
                single = seeds in ('1', '0', 'real')
                nH = 'n_moved' if single else None
                nF = 'n_stayed' if single else None
                h = num('Q%s%sH%s' % (tag, pn, split), f, 'H3', nH, **kw)
                fa = num('Q%s%sF%s' % (tag, pn, split), f, 'F3', nF, **kw)
                ex = d_exact_from_row(f, **kw) if single else None
                d = num('Q%s%sD%s' % (tag, pn, split), f, 'dprime', exact=ex, **kw)
                lo = num('Q%s%sD%sLo' % (tag, pn, split), f, 'd_lo', **kw)
                hi = num('Q%s%sD%sHi' % (tag, pn, split), f, 'd_hi', **kw)
                add('Q%s%sD%sCI' % (tag, pn, split), '%s [%s, %s]' % (fmt(d), fmt(lo), fmt(hi)), f, 'see parts', 'dprime,d_lo,d_hi', '',
                    'combined')
                add('Q%s%sRow%s' % (tag, pn, split), '%s & %s & %s [%s, %s]' % (fmt(h), fmt(fa), fmt(d), fmt(lo), fmt(hi)), f,
                    'see parts', 'H3,F3,dprime,d_lo,d_hi', '', 'table cells H & F & d [lo, hi]')
    # prompts P1-P3 on development: one range per measure
    for pt, pn in (('+0', ''), ('+2', 'Long')):
        for col, m in (('H3', 'H'), ('F3', 'F'), ('dprime', 'D')):
            vals = []
            for r in ('P1', 'P2', 'P3'):
                row, line, desc = pick(R1, point=pt, group='ALL126', row=r)
                vals.append((Decimal(row[col]), row[col], line, desc))
            lo, hi = min(vals), max(vals)
            nlo = rnd(lo[1], 399 if m == 'H' else (608 if m == 'F' else None), 2,
                      d_exact_from_row(R1, point=pt, group='ALL126', row=lo[3].split('row=')[1]) if m == 'D' else None,
                      'QPrompt%s%sMin' % (pn, m))
            nhi = rnd(hi[1], 399 if m == 'H' else (608 if m == 'F' else None), 2,
                      d_exact_from_row(R1, point=pt, group='ALL126', row=hi[3].split('row=')[1]) if m == 'D' else None,
                      'QPrompt%s%sMax' % (pn, m))
            add('QPrompt%s%sMin' % (pn, m), fmt(nlo), R1, 'line %d [%s] (min of P1-P3)' % (lo[2], lo[3]), col, lo[1])
            add('QPrompt%s%sMax' % (pn, m), fmt(nhi), R1, 'line %d [%s] (max of P1-P3)' % (hi[2], hi[3]), col, hi[1])
            add('QPrompt%s%sRange' % (pn, m), '%s to %s' % (fmt(nlo), fmt(nhi)), R1, 'P1-P3', col, '', 'range')
    # video models on subsets (development, short look) and the base model at the long look
    num('QCogDDev', R1, 'dprime', point='+0', group='SUB_COGVX5BI2V', row='COGVX5BI2V')
    num('QCogRecDev', R1, 'n_rec', places=0, point='+0', group='SUB_COGVX5BI2V', row='COGVX5BI2V')
    num('QWanDDev', R1, 'dprime', point='+0', group='SUB_WANI2V14B', row='WANI2V14B')
    num('QWanRecDev', R1, 'n_rec', places=0, point='+0', group='SUB_WANI2V14B', row='WANI2V14B')
    num('QCogDTest', TR, 'dprime', point='+0', group='SUB_COGVX5BI2V', row='COGVX5BI2V')
    num('QCogRecTest', TR, 'n_rec', places=0, point='+0', group='SUB_COGVX5BI2V', row='COGVX5BI2V')
    # paired differences, ours minus row (d', F)
    for tag, r in (('Base', 'BASE'), ('Phys', 'NAIVE'), ('Big', 'VACE14B'), ('Copy', 'FROZEN_VIDEO')):
        for split, f, grp in (('Dev', R1, 'ALL126'), ('Test', TR, 'ALL47')):
            for pt, pn in (('+0', ''), ('+2', 'Long')):
                ci('QOursMinus%s%sD%s' % (tag, pn, split), f, ('M_minus_row_dd', 'dd_lo', 'dd_hi'), sign=True,
                   point=pt, group=grp, row=r)
                ci('QOursMinus%s%sF%s' % (tag, pn, split), f, ('M_minus_row_dF3', 'dF3_lo', 'dF3_hi'), sign=True,
                   point=pt, group=grp, row=r)
    for split, f, grp in (('Dev', R1, 'ALL126'), ('Test', TR, 'ALL47')):
        ci('QOursMinusPromptOneF%s' % split, f, ('M_minus_row_dF3', 'dF3_lo', 'dF3_hi'), sign=True, point='+0', group=grp, row='P1')
    # states, and true states through the scene memory
    num('QOursStateFDev', R1, 'F3', 'n_stayed', point='+0', group='STATE', row='METHOD_STATE')
    num('QOursStateDDev', R1, 'dprime', point='+0', group='STATE', row='METHOD_STATE')
    for pt, pn in (('+0', ''), ('+2', 'Long')):
        num('QTrueState%sDDev' % pn, AB, 'value', point=pt, row='T0_GT', metric='d')
        num('QTrueState%sFDev' % pn, AB, 'value', 608, point=pt, row='T0_GT', metric='F3')
        num('QVideoRender%sDDev' % pn, AB, 'value', point=pt, row='CV750_GT', metric='d')
        num('QVideoRender%sFDev' % pn, AB, 'value', 608, point=pt, row='CV750_GT', metric='F3')
        num('QVideoRender%sGoneDev' % pn, AB, 'value', point=pt, row='CV750_GT', metric='gone_moved')
    num('QTrueStateDTest', TR, 'dprime', point='+0', group='EXTRA', row='T0_GT')
    # slide without toppling (share of moved pins that end standing): ours vs reality
    for who, r in (('Ours', 'LIMIT_METHOD_MOVED_NOT_FELL'), ('Real', 'LIMIT_REAL_MOVED_NOT_FELL')):
        for split, f in (('Dev', R1), ('Test', TR)):
            num('QSlide%s%s' % (who, split), f, 'H3', 'n_objects', point='+0', group='LIMIT', row=r)
            pct('QSlide%s%sPct' % (who, split), f, 'H3', 'n_objects', point='+0', group='LIMIT', row=r)

    # ---- coverage (R2 dev, test_coverage test)
    for pt, pn in (('+0', ''), ('+2', 'Long')):
        p = pt
        for tag, r in (('Ours', 'METHOD'), ('Base', 'BASE'), ('Phys', 'NAIVE'), ('Ltx', 'LTXV4')):
            num('QCov%s%sDev' % (tag, pn), R2, 'coverage', 'n_rec', point=p, row=r, K='4')
            pct('QCov%s%sDevPct' % (tag, pn), R2, 'coverage', 'n_rec', point=p, row=r, K='4')
        for tag, r in (('Ours', 'METHOD'), ('Base', 'BASE'), ('Phys', 'NAIVE')):
            num('QCov%s%sTest' % (tag, pn), TC, 'coverage', 'n_rec', point=pt, row=r, K='4')
            pct('QCov%s%sTestPct' % (tag, pn), TC, 'coverage', 'n_rec', point=pt, row=r, K='4')
        ci('QCovOursMinusBase%sTest' % pn, TC, ('M_picture_minus_row', 'pdiff_lo', 'pdiff_hi'), 'n_rec', sign=True,
           point=pt, row='BASE', K='4')
        ci('QCovOursMinusPhys%sTest' % pn, TC, ('M_picture_minus_row', 'pdiff_lo', 'pdiff_hi'), 'n_rec', sign=True,
           point=pt, row='NAIVE', K='4')
        ci('QCovOursMinusBase%sDev' % pn, R2, ('M_picture_minus_row', 'pdiff_lo', 'pdiff_hi'), 'n_rec', sign=True,
           point=p, row='BASE', K='4')
        # state level
        num('QCovState%sDev' % pn, R2, 'coverage', 'n_rec', point=p, row='SYS-M', K='4')
        pct('QCovState%sDevPct' % pn, R2, 'coverage', 'n_rec', point=p, row='SYS-M', K='4')
        num('QCovStateNoSel%sDev' % pn, R2, 'coverage', 'n_rec', point=p, row='SYSMW', K='4')
        num('QCovStatePhys%sDev' % pn, R2, 'coverage', 'n_rec', point=p, row='NAIVE_STATE', K='4')
        ci('QCovStateMinusNoSel%sDev' % pn, R2, ('M_state_minus_row', 'diff_lo', 'diff_hi'), 'n_rec', sign=True,
           point=p, row='SYSMW', K='4')
        ci('QCovStateMinusNoSel%sTest' % pn, TC, ('M_state_minus_row', 'diff_lo', 'diff_hi'), 'n_rec', sign=True,
           point=pt, row='SYSMW', K='4')
        num('QCovStateNoSel%sTest' % pn, TC, 'coverage', 'n_rec', point=pt, row='SYSMW', K='4')
        num('QCovState%sTest' % pn, TC, 'coverage', 'n_rec', point=pt, row='SYS-M', K='4')
        num('QCovParticles%sTest' % pn, TC, 'coverage', 'n_rec', point=pt, row='UPPER_BOUND', K='1000')
        pct('QCovParticles%sTestPct' % pn, TC, 'coverage', 'n_rec', point=pt, row='UPPER_BOUND', K='1000')
        # E1 control (state level, development)
        num('QCovParticles%sDev' % pn, E1K, 'value', 126, point=pt, row='SUMMARY', quantity='particles_hold_truth (upper bound)')
        pct('QCovParticles%sDevPct' % pn, E1K, 'value', 126, point=pt, row='SUMMARY',
            quantity='particles_hold_truth (upper bound)')
        num('QChanceB%sDev' % pn, E1K, 'value', point=pt, row='SUMMARY', quantity='chance_B (n_out random outcomes)')
        pct('QChanceB%sDevPct' % pn, E1K, 'value', point=pt, row='SUMMARY', quantity='chance_B (n_out random outcomes)')
        ci('QParticlesMinusB%sDev' % pn, E1K, ('value', 'lo', 'hi'), sign=True, point=pt, row='SUMMARY',
           quantity='particles minus chance_B')
        num('QNout%sDev' % pn, E1K, 'value', places=0, point=pt, row='SUMMARY', quantity='n_out')
        for K in ('1', '4', '8', '16'):
            kn = {'1': 'One', '4': 'Four', '8': 'Eight', '16': 'Sixteen'}[K]
            num('QCovK%s%sDev' % (kn, pn), E1K, 'value', 126, point=pt, row='METHOD', K=K)
            pct('QCovK%s%sDevPct' % (kn, pn), E1K, 'value', 126, point=pt, row='METHOD', K=K)
            num('QCovKPhys%s%sDev' % (kn, pn), E1K, 'value', 126, point=pt, row='NAIVE', K=K)
            num('QCovKChance%s%sDev' % (kn, pn), E1K, 'value', point=pt, row='B', K=K)
        num('QCovReal%sDev' % pn, R2, 'coverage', 'n_rec', point=p, row='REAL', K='1')

    # ---- ablations (development) for Table 2
    for pt, pn in (('+0', ''), ('+2', 'Long')):
        ci('QAbPhysD%s' % pn, AB, ('value', 'lo', 'hi'), sign=True, point=pt, row='NAIVE',
           ablation='no gate (naive physics, same renderer)', metric="method minus row d'")
        ci('QAbPhysF%s' % pn, AB, ('value', 'lo', 'hi'), sign=True, point=pt, row='NAIVE',
           ablation='no gate (naive physics, same renderer)', metric='method minus row F3')
        ci('QAbNoSelCov%s' % pn, AB, ('value', 'lo', 'hi'), 126, sign=True, point=pt, row='SYSMW',
           metric='coverage@4; method minus row')
        ci('QAbRuleD%s' % pn, AB, ('value', 'lo', 'hi'), sign=True, point=pt, row='RULEGATE_A0',
           metric="method minus row d'")
        ci('QAbVideoD%s' % pn, AB, ('value', 'lo', 'hi'), sign=True, point=pt, row='BASE', metric="method minus row d'")
        ci('QAbFirstD%s' % pn, AB, ('value', 'lo', 'hi'), sign=True, point=pt, row='SYS-M',
           metric="d' future 1 minus mean of 4")
    # the same comparisons on the test set (test_rows / test_coverage)
    ci('QAbPhysDTest', TR, ('M_minus_row_dd', 'dd_lo', 'dd_hi'), sign=True, point='+0', group='ALL47', row='NAIVE')
    ci('QAbPhysFTest', TR, ('M_minus_row_dF3', 'dF3_lo', 'dF3_hi'), sign=True, point='+0', group='ALL47', row='NAIVE')
    ci('QAbRuleDTest', TR, ('M_minus_row_dd', 'dd_lo', 'dd_hi'), sign=True, point='+0', group='STATE', row='RULEGATE_A0')
    ci('QAbVideoDTest', TR, ('M_minus_row_dd', 'dd_lo', 'dd_hi'), sign=True, point='+0', group='ALL47', row='BASE')

    # ---- blind labellers on the method's pictures after the fix (pooled rows; plausibility per labeller)
    for tag, r in (('Ours', 'METHOD_POSTFIX'), ('Real', 'REAL'), ('Base', 'BASE')):
        ci('QBlind%sMoved' % tag, E3, ('moved_MOVED', 'moved_MOVED_lo', 'moved_MOVED_hi'), 'n_moved', source='postfix', row=r,
           labeller='pooled')
        pct('QBlind%sMovedPct' % tag, E3, 'moved_MOVED', 'n_moved', source='postfix', row=r, labeller='pooled')
        num('QBlind%sStayedMoved' % tag, E3, 'stayed_MOVED', 'n_stayed', source='postfix', row=r, labeller='pooled')
    for lab in ('L1', 'L2'):
        num('QPlaus%s' % {'L1': 'One', 'L2': 'Two'}[lab], E3, 'frame_plausible', places=0, source='postfix',
            row='METHOD_POSTFIX', labeller=lab)
    num('QPlausClips', E3, 'n_clips', places=0, source='postfix', row='METHOD_POSTFIX', labeller='L1')
    num('QBlindRec', E3, 'n_clips', places=0, source='postfix', row='METHOD_POSTFIX', labeller='L1',
        note='one clip per recording: the audit covers this many recordings')

    # ---- cube stacks, development part, state level (cube2_state_rows.csv; dprime over all cubes from score.json)
    num('QCubeRec', CUBE, 'n_usable', places=0, point='2', row='CUBE-METHOD')
    ci('QCubeDUnd', CUBE, ('S1_dprime_und', 'S1_lo', 'S1_hi'), point='2', row='CUBE-METHOD')
    for tag, r in (('Ours', 'CUBE-METHOD'), ('Copy', 'FROZEN'), ('Phys', 'NAIVE'), ('Clim', 'CLIM'), ('NoSel', 'SYSMW')):
        for pt, pn in (('2', 'Long'), ('0', '')):
            num('QCubeCov%s%s' % (tag, pn), CUBE, 'cov4', 'n_usable', point=pt, row=r)
            pct('QCubeCov%s%sPct' % (tag, pn), CUBE, 'cov4', 'n_usable', point=pt, row=r)
    ci('QCubeCovMinusCopyLong', CUBE, ('S2_minus_frozen', 'S2_lo', 'S2_hi'), 'n_usable', sign=True, point='2', row='CUBE-METHOD')
    ci('QCubeFMinusPhysLong', CUBE, ('S3_minus_naive', 'S3_lo', 'S3_hi'), sign=True, point='2', row='CUBE-METHOD')
    num('QCubeHShort', CUBE, 'H_und', 'n_und_moved', point='0', row='CUBE-METHOD')
    num('QCubeFShort', CUBE, 'F_und', 'n_und_stayed', point='0', row='CUBE-METHOD')
    row, line, desc = pick(CUBE, point='0', row='CUBE-METHOD')
    mv, st = int(row['n_und_moved']), int(row['n_und_stayed'])
    add('QCubeCubes', str(mv + st), CUBE, 'line %d [%s]' % (line, desc), 'n_und_moved + n_und_stayed', '%d+%d' % (mv, st))
    add('QCubeMovedShortPct', '%s' % (Decimal(mv * 100) / Decimal(mv + st)).quantize(Decimal(1), rounding=ROUND_HALF_UP), CUBE,
        'line %d [%s]' % (line, desc), 'n_und_moved / (n_und_moved + n_und_stayed)', '%d/%d' % (mv, mv + st),
        'at the short look no cube is yet seen moving, so every cube is scored')
    sj = json.load(open(OO + '/' + CUBEJ))
    for tag, r in (('Ours', 'CUBE-METHOD'), ('Copy', 'FROZEN'), ('Phys', 'NAIVE')):
        v = sj['2'][r]['dprime_all']
        add('QCubeDAll%sLong' % tag, fmt(rnd(repr(v), None, 2, None, 'QCubeDAll' + tag)), CUBEJ, '["2"]["%s"]' % r, 'dprime_all',
            repr(v))

    # ---- card W19c: coverage share as whole percent (state level, without the selector)
    for pt, pn in (('+0', ''), ('+2', 'Long')):
        pct('QCovStateNoSel%sDevPct' % pn, R2, 'coverage', 'n_rec', point=pt, row='SYSMW', K='4')

    # ---- card W19c: exploratory checks of Dec 18 (decision.md C74, C74a, C75; verifiers V_K1, V_K1b, V_K2b), development
    # K2b part A: per-pin AUC on pins not seen moving, method's real inputs, short look
    for name, arm, model in (('QAucShareDev', 'SHARE', '-'), ('QAucGateDev', 'GATE', '-'), ('QAucGeoDev', 'GEO-EST', 'logit'),
                             ('QAucGeoShareDev', 'GEO-EST+q', 'logit')):
        num(name, K2B, 'value', note='EXPLORATORY (C75, V_K2b)', part='A', arm=arm, model=model, metric='AUC')
    ci('QAucGeoShareMinusShareDev', K2B, ('value', 'lo', 'hi'), sign=True, part='A', arm='GEO-EST+q - SHARE', model='logit',
       metric='dAUC')
    # K2b part B: coverage of whole outcomes, futures drawn pin by pin from the selector's probabilities (no joint structure)
    for K, kn in (('1', 'One'), ('4', 'Four'), ('16', 'Sixteen')):
        for tag, s in (('Ours', 'S6'), ('Indep', 'INDEP-GATE')):
            pct('QJoint%s%sDevPct' % (tag, kn), K2J, 'value', 126, part='B', sampler=s, K=K, quantity='coverage')
    # K1b: ranker over whole outcomes, scored on the recordings it was fitted on (short look)
    pct('QRankerFourDevPct', K1B, 'value', 126, stage='gate2', point='+0', row='in-sample ranker cov4')
    # K1 gate 1: cube stacks, development, particles hold the real outcome vs as many base-rate guesses
    for pt, pn in (('+0', ''), ('+2', 'Long')):
        pct('QCubeHold%sPct' % pn, K1C, 'value', 108, scene_type='cube_stacks', point=pt,
            quantity='particles_hold_truth (not seen moving)')
        pct('QCubeChance%sPct' % pn, K1C, 'value', scene_type='cube_stacks', point=pt, quantity='chance_B (E1 rule, gating)')
    # K2 (older inputs: the pre-fix teacher features; context only, C74a)
    num('QOldAucShareDev', K2O, 'value', note='EXPLORATORY, older inputs (C74, C74a)', point='0', arm='SHARE', model='-',
        metric='AUC')
    num('QOldAucGeoDev', K2O, 'value', note='EXPLORATORY, older inputs; geometry folder later found stale (C75)', point='0',
        arm='GEO-EST', model='logit', metric='AUC')

    # number of sealed cube recordings (never opened), from decision.md
    m = re.search(r'Sealed cube part \((\d+) recordings\)', txt)
    ln = txt[:m.start()].count('\n') + 1
    add('QCubeSealed', m.group(1), DEC, 'line %d' % ln, 'regex "Sealed cube part \\((\\d+) recordings\\)"', m.group(1),
        'count of sealed cube recordings; none opened')

    # ---- card W19c: first-seed base video model on the test set (the planned comparisons use seed 0).
    # F(base, seed 0) = F(method) - [F(method) - F(base seed 0)], both over the 196 resting pins; F(method) from test_rows
    # (METHOD, ALL47, +0), the difference from test_run/hypotheses/TEST_hypotheses.csv row EX6.
    row, line, desc = pick(TR, point='+0', group='ALL47', row='METHOD')
    ns = int(row['n_stayed'])
    km = round(Fraction(row['F3']) * ns)
    hrow, hline, hdesc = pick(TH, id='EX6')
    kd = round(Fraction(hrow['stat']) * ns)
    assert abs(Fraction(km, ns) - Fraction(row['F3'])) <= Fraction(1, 20000)
    assert abs(Fraction(kd, ns) - Fraction(hrow['stat'])) <= Fraction(1, 20000)
    v = (Decimal(km - kd) / Decimal(ns)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    add('QBaseFTestSeedOne', fmt(v), TH, 'line %d [%s] with %s line %d [%s]' % (hline, hdesc, TR, line, desc), 'F3 - stat',
        '%d/%d - %d/%d' % (km, ns, kd, ns), 'derived: (%d-%d)/%d resting pins' % (km, kd, ns))
    # ---- card W19e: the planned (pre-registered) sensitivity difference against the base video model's first seed,
    # test set, short look: TEST_hypotheses.csv row A1 (stat, lo, hi).
    ci('QPlanBaseDTest', TH, ('stat', 'lo', 'hi'), sign=True, id='A1')
    return REG


# ------------------------------------------------------------------------------------------------ write / check
def tex(reg):
    out = ['% numbers2.tex: written by code/report2_numbers.py (card W19a). Do not edit; provenance in',
           '% tables/night/report2_numbers_provenance.csv. Every value comes from a verified table (see the script header).']
    for e in reg:
        out.append('\\newcommand{\\%s}{%s}' % (e['name'], e['value']))
    return '\n'.join(out) + '\n'


ALLOW = ['VACE-1.3B', 'VACE-14B', 'CogVideoX-5B', 'Wan2.1-I2V-14B', 'Wan2.1', '3D', 'CC BY-NC 4.0', 'CVPR',
         'fig2_teaser', 'fig2_method', 'fig2_dprime', 'fig2_coverage', 'fig2_grid', 'fig2_cube',
         '(1-g_i)^{1-m_i}', 'm_i{=}1', '^{-1}',
         # card W19b: 'm4999' and 'Opus 5.5' removed with the old How You Used AI text
         'g_i', 'm_i', 'x_1', 'x_2', 'H_1', 'H_0', 'p_1', 'p_2', 'p_3']
STRIP = [r'(?<!\\)%.*', r'\\(?:cite|citep|citet|ref|label|includegraphics|input|eqref|url|href|setlength|vspace|hspace|'
         r'bibliography|bibliographystyle|figslot|cmidrule)\s*(?:\[[^\]]*\])?(?:\([^)]*\))?\{[^{}]*\}',
         r'\\figslot\{[^}]*\}\{[^}]*\}\{[^}]*\}', r'\\begin\{(?:tabular|tabular\*|table|table\*|figure|figure\*)\}'
         r'(?:\[[^\]]*\])?(?:\{(?:[^{}]|\{[^{}]*\})*\})?', r'\\multicolumn\{\d+\}', r'[0-9.]+\\(?:textwidth|linewidth|columnwidth)',
         r'\{-?[0-9.]+\s*(?:pt|em|ex|mm|cm|in)\}', r'\[A-Za-z]+']
NUMRX = re.compile(r'\d+(?:[.,]\d+)*')


def scan(files):
    bad = []
    names = {e['name'] for e in REG}
    for f in files:
        if not os.path.exists(f):
            continue
        for i, line in enumerate(open(f).read().split('\n'), 1):
            for m in re.finditer(r'\\(Q[A-Za-z]+)', re.sub(r'(?<!\\)%.*', '', line)):
                if m.group(1) not in names and m.group(1) not in ('QDef',):
                    bad.append('%s:%d undefined macro \\%s' % (os.path.relpath(f, OO), i, m.group(1)))
            s = line
            for rx in STRIP:
                s = re.sub(rx, ' ', s)
            for a in sorted(ALLOW, key=len, reverse=True):
                s = s.replace(a, ' ')
            for m in NUMRX.finditer(s):
                bad.append('%s:%d literal %r in: %s' % (os.path.relpath(f, OO), i, m.group(), line.strip()[:110]))
    return bad


def main():
    reg = build()
    names = [e['name'] for e in reg]
    assert len(names) == len(set(names))
    if '--check' in sys.argv:
        bad = False
        cur = open(OUT).read() if os.path.exists(OUT) else ''
        if cur != tex(reg):
            bad = True
            old = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}\n', cur))
            for e in reg:
                if old.get(e['name']) != e['value']:
                    print('MISMATCH \\%s: file %r, tables %r' % (e['name'], old.get(e['name']), e['value']))
            print('FAIL: numbers2.tex is stale or missing')
        else:
            print('numbers2.tex current (%d macros)' % len(reg))
        lits = scan(SCAN)
        for b in lits:
            print('  ' + b)
        print('%d hand-typed number(s) or undefined \\Q macro(s) in %s' % (len(lits), ', '.join(os.path.basename(f) for f in SCAN)))
        bad |= bool(lits)
        for t in TIES:
            print('tie: ' + t)
        print('CHECK2 ' + ('FAILED' if bad else 'PASSED'))
        sys.exit(1 if bad else 0)
    with open(OUT, 'w') as fh:
        fh.write(tex(reg))
    with open(PROV, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['macro', 'value', 'file', 'row', 'column', 'raw_cell', 'note'])
        for e in reg:
            w.writerow([e['name'], e['value'], e['file'], e['row'], e['column'], e['raw'], e['note']])
    print('wrote %s (%d macros) and %s' % (OUT, len(reg), PROV))
    for t in TIES:
        print('tie: ' + t)


if __name__ == '__main__':
    main()
