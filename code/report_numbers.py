"""Course report and extended report: every number comes from a project file through this script (card W1).

    python3 -I code/report_numbers.py           -> report/common/numbers.tex, tables/report_numbers_provenance.csv
    python3 -I code/report_numbers.py --check   -> exit 1 if (a) numbers.tex on disk differs from what the sources give now
                                                   (a macro no longer matches its csv cell), (b) a constant of
                                                   tables/report_constants.csv no longer matches its source, or (c) a
                                                   numeric literal in report/{course,ext,common}/*.tex is neither a macro
                                                   nor an exact allowed string of report_constants.csv.

Helpers (_fmt, selectors) follow code/v1_numbers.py; v1's registry is NOT imported (it opens a sealed list).
Differences to v1: CSV files are read block by block (a line starting with '#' ends a block; the next line is a new header),
so the paired-difference blocks of tables/sys_belief3.csv are readable; a source may be a glob; a row value may list
alternatives 'a|b'; 'mean rows[...] . col'; entries marked pending_ok print 'pending' while their row does not exist (any
other missing value is an error); ROW entries print a whole table row (or one 'pending' cell spanning it).
"""
import csv, glob, json, os, re, sys
from decimal import Decimal, ROUND_HALF_EVEN

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
# card W10 (C58): the rule-gate row is switched in ONE line, in code/rulegate_switch.py
sys.path.insert(0, OO + '/code')
from rulegate_switch import RULEGATE_ROW, RULEGATE_NOTE  # noqa: E402
# build W16 (C65b, C67, C67a; V33): switches for unverified post-fix cells, the cube state result and the TEST tables
import report_switches as SW  # noqa: E402
NUMBERS = OO + '/report/common/numbers.tex'
PROV = OO + '/tables/report_numbers_provenance.csv'
CONST = 'tables/report_constants.csv'
TEXDIRS = [OO + '/report/course', OO + '/report/ext', OO + '/report/common']
PENDING = 'pending'
REG = []


def V(name, src, sel, fmt, tf='', pending_ok=False, note=''):
    REG.append(dict(kind='V', name=name, src=src, sel=sel, fmt=fmt, tf=tf, pending_ok=pending_ok, note=note))


def CI(name, src, row, cols, fmt, pending_ok=False, note='', tf=''):
    """name, nameLo, nameHi from one row; cols 'mean,lo,hi'."""
    for suf, col in zip(('', 'Lo', 'Hi'), cols.split(',')):
        V(name + suf, src, row + ' . ' + col, fmt, tf=tf, pending_ok=pending_ok, note=note)


def COMB(name, tf, a, b, fmt, note=''):
    REG.append(dict(kind='COMB', name=name, src=a[0] + ' ; ' + b[0], sel=a[1] + ' ; ' + b[1], fmt=fmt, tf=tf, parts=(a, b),
                    pending_ok=False, note=note))


def ROW(name, src, cells, note=''):
    """A table row: cells = list of (selector, fmt, kind) with kind '' (plain) or 'ci' (selector names mean,lo,hi columns:
    printed 'm [lo, hi]'). Missing row -> 'pending' (all cells missing -> one multicolumn cell)."""
    REG.append(dict(kind='ROW', name=name, src=src, sel=' | '.join(c[0] for c in cells), cells=cells, fmt='', tf='',
                    pending_ok=True, note=note))


# ---------------------------------------------------------------- csv / selectors
_cache = {}


def _blocks(path):
    """list of row dicts, every block of the file (block = header line + rows of the same width)."""
    if path in _cache:
        return _cache[path]
    out, hdr = [], None
    for r in csv.reader(open(path)):
        if not r or not ''.join(r).strip():
            continue
        if r[0].startswith('#'):
            hdr = None
            continue
        if hdr is None:
            hdr = [h.strip() for h in r]
            continue
        if len(r) == len(hdr):
            out.append(dict(zip(hdr, [c.strip() for c in r])))
    _cache[path] = out
    return out


def _files(src):
    return sorted(glob.glob(OO + '/' + src)) if any(ch in src for ch in '*?[') else [OO + '/' + src]


def _where(s):
    out = []
    for part in s.split(';'):
        if part.strip():
            k, v = part.split('=', 1)
            out.append((k.strip(), set(x.strip() for x in v.split('|'))))
    return out


def _match(r, w):
    # card W13: a value '*' means "any non-empty cell" (to pick the paired-difference rows of tables/cube_rows_score.csv)
    return all((r.get(k) not in (None, '')) if vs == {'*'} else (r.get(k) in vs) for k, vs in w)


def _num(x):
    return Decimal(str(x).strip().replace(',', ''))


class Missing(Exception):
    pass


def _cell(src, sel):
    files = _files(src)
    m = re.match(r'^row\[(.*?)\] \. (\w+)(?: ~ (.+))?$', sel)
    if m:
        w = _where(m.group(1))
        cands = []
        for f in files:
            if os.path.exists(f):
                cands += [r for r in _blocks(f) if _match(r, w) and m.group(2) in r]
        if not cands:
            raise Missing('%s %s: no row' % (src, sel))
        vals = set(r[m.group(2)] for r in cands)
        assert len(vals) == 1, '%s %s: %d rows match with different values %s' % (src, sel, len(cands), sorted(vals)[:4])
        c = vals.pop()
        if m.group(3):
            g = re.search(m.group(3), c)
            assert g, '%s %s: no regex match in %r' % (src, sel, c)
            c = g.group(1)
        return _num(c)
    for f in files:
        if not os.path.exists(f):
            raise Missing(src)
    path = files[0]
    m = re.match(r'^count rows\[(.*?)\]$', sel)
    if m:
        return Decimal(sum(1 for r in _blocks(path) if _match(r, _where(m.group(1)))))
    m = re.match(r'^mean rows\[(.*?)\] \. (\w+)$', sel)
    if m:
        v = [_num(r[m.group(2)]) for r in _blocks(path) if _match(r, _where(m.group(1)))]
        assert v, 'no rows'
        return sum(v) / Decimal(len(v))
    m = re.match(r'^key (.+)$', sel)
    if m:
        o = json.load(open(path))
        for k in m.group(1).split('.'):
            o = o[int(k)] if isinstance(o, list) else o[k]
        return _num(repr(o) if isinstance(o, float) else o)
    m = re.match(r'^count files$', sel)
    if m:
        return Decimal(len(files))
    m = re.match(r'^regex (.+)$', sel, re.S)
    if m:
        found = re.findall(m.group(1), open(path).read())
        assert found and len(set(found)) == 1, '%s %s: matches %r' % (src, sel, found[:5])
        return _num(found[0])
    raise ValueError('unknown selector ' + sel)


KCLIPS = {'REAL': 1, 'BASE': 3, 'LORA_D': 3, 'FROZEN_VIDEO': 1}
# card W4: video_rows_r4.csv, clips per object = entries of its 'seeds' column (REAL and FROZEN_VIDEO: one frame)
KCLIPS4 = {'REAL': 1, 'BASE': 3, 'LORA_D': 3, 'FROZEN_VIDEO': 1, 'P1': 1, 'P2': 1, 'P3': 1, 'T0_GT': 1, 'T0_SYS': 4,
           'T0_NAIVE': 4}
TIES = []


def _halfway(v, fmt):
    m = re.match(r'^%\+?,?(?:\.(\d+))?[df]$', fmt)
    q = Decimal(1).scaleb(-int(m.group(1) or 0))
    return (abs(v) / q) % 1 == Decimal('0.5')


def _tie(src, sel, v, fmt):
    """A cell on a rounding half: recompute the exact share from the count columns when the number of samples per object
    is known (belief rows: 3 samples; video rows of KCLIPS), else keep half-even. Every tie is listed in TIES."""
    if not _halfway(v, fmt):
        return v
    m = re.match(r'^(row\[(.*?)\]) \. (H|F|H3|F3)$', sel)
    mult = None
    if m and 'video_rows_r4' in src:                 # card W4: clips per object from the seeds column of each v4 row
        rows = [x for k, x in _where(m.group(2)) if k == 'row']
        names = rows[0] if rows else set()
        mult = KCLIPS4.get(next(iter(names))) if len(names) == 1 else None
    elif m and src.endswith('sys_belief3.csv'):
        mult = 3
    elif m and src.endswith('pilot500.csv'):
        mult = 1                                     # card W3: pilot rows, one clip per object
    elif m and 'video_rows_r2' in src:
        rows = [x for k, x in _where(m.group(2)) if k == 'row']
        names = rows[0] if rows else set()
        mult = KCLIPS.get(next(iter(names))) if len(names) == 1 else None
    if mult is None:
        TIES.append('%s %s = %s: half-even (no count resolution)' % (src, sel, v))
        return v
    n = _cell(src, m.group(1) + ' . ' + ('n_moved' if m.group(3).startswith('H') else 'n_stayed'))
    k = (v * n * mult).to_integral_value()
    exact = k / (n * mult)
    assert abs(exact - v) <= Decimal('0.00005'), (src, sel, v, exact)
    TIES.append('%s %s = %s resolved from counts: %s/%s = %s' % (src, sel, v, k, n * mult, exact))
    return exact


def _fmt(v, fmt):
    m = re.match(r'^%(\+?)(,?)(?:\.(\d+))?([df])$', fmt)
    assert m, 'bad format ' + fmt
    q = Decimal(1).scaleb(-int(m.group(3) or 0))
    r = v.quantize(q, rounding=ROUND_HALF_EVEN)
    if m.group(4) == 'd' and not m.group(3):
        assert v == v.to_integral_value(), 'format %s on non-integer %s' % (fmt, v)
    s = ('{:,f}' if m.group(2) else '{:f}').format(abs(r))
    sign = '\\m' if (r.is_signed() and r != 0) else ('+' if m.group(1) else '')
    return sign + s


def evaluate(e):
    if e['kind'] == 'TXT':      # build W16: words and pre-formatted cells of the TEST files
        return e['fn']()
    if e['kind'] == 'COMB':
        a, b = (_cell(*p) for p in e['parts'])
        v = {'sum': a + b, 'diff': a - b, 'halfdiff': (a - b) / 2}[e['tf']]
        return dict(value=_fmt(v, e['fmt']), raw='%s ; %s' % (a, b))
    if e['kind'] == 'ROW':
        txt, raws, miss = [], [], 0
        for sel, fmt, kind in e['cells']:
            try:
                if kind == 'ci':
                    mm = re.match(r'^(row\[.*?\]) \. (\w+),(\w+),(\w+)$', sel)
                    vs = [_cell(e['src'], mm.group(1) + ' . ' + c) for c in mm.group(2, 3, 4)]
                    txt.append('%s [%s, %s]' % tuple(_fmt(v, fmt) for v in vs))
                    raws.append('/'.join(map(str, vs)))
                else:
                    v = _tie(e['src'], sel, _cell(e['src'], sel), fmt)
                    txt.append(_fmt(v, fmt))
                    raws.append(str(v))
            except Missing:
                miss += 1
                txt.append(PENDING)
                raws.append('')
        if miss == len(e['cells']):
            return dict(value='\\multicolumn{%d}{c}{\\textit{pending}}' % len(e['cells']), raw='', flag='PENDING')
        return dict(value=' & '.join(txt), raw=' ; '.join(raws), flag='PARTLY PENDING' if miss else '')
    try:
        v = _cell(e['src'], e['sel'])
    except Missing:
        if e['pending_ok']:
            return dict(value='\\textit{pending}', raw='', flag='PENDING')
        raise
    if e['tf'] == 'x100':
        v = v * 100
    elif e['tf'] == 'rec126':
        # card W3: shares over the 126 dev recordings (and their bootstrap bounds, differences) are multiples of 1/126;
        # recover the exact share from the 4-decimal cell so that a cell stored on a rounding half prints as the verifier's
        k = (v * 126).to_integral_value()
        assert abs(k / Decimal(126) - v) <= Decimal('0.00005'), (e['name'], v)
        v = k / Decimal(126)
    elif e['tf'] == 'halfup3':
        # card W3 / V10 flag 12: paired differences printed with 3 decimals; a 4-decimal cell on a half (e.g. -0.0065) is
        # rounded away from zero, which reproduces the verified record (C17: -.007)
        from decimal import ROUND_HALF_UP
        v = v.quantize(Decimal('0.001'), rounding=ROUND_HALF_UP)
    else:
        v = _tie(e['src'], e['sel'], v, e['fmt'])
    return dict(value=_fmt(v, e['fmt']), raw=str(v), flag='')


# ---------------------------------------------------------------- registry
T = 'tables/'
DEC = 'decision.md'
VR2 = T + 'video_rows_r2.csv'
VR2G = T + 'video_rows_r2*.csv'           # new scorer tables may be written next to it (the scorer never overwrites)
SB3 = T + 'sys_belief3.csv'
G1 = T + 'g1_resolution.csv'
RO2 = T + 'readout2_real.csv'
OVF = T + 'ovf_summary.csv'

# protocol and rules (read from code and from the written rules)
V('nLookShort', 'code/score.py', r'regex LOOK = \{0: (\d+), 2: \d+, 8: \d+\}', '%d', note='frames seen at +0')
V('nLookMid', 'code/score.py', r'regex LOOK = \{0: \d+, 2: (\d+), 8: \d+\}', '%d', note='frames seen at +2')
V('nLookLong', 'code/score.py', r'regex LOOK = \{0: \d+, 2: \d+, 8: (\d+)\}', '%d', note='frames seen at +8')
V('nMovedDispCm', 'code/sensitivity_outcome.py', r'regex if D == ([0-9.]+) and T == [0-9.]+: ', '%d', tf='x100')
V('nFellTiltDeg', 'code/sensitivity_outcome.py', r'regex if D == [0-9.]+ and T == ([0-9.]+): ', '%d')
V('nParticles', T + 'g0d.csv', 'row[row=A0; point=0] . N_values', '%,d', note='members per A0 forecast')
V('nDevRecordings', VR2, 'row[readout=v2; row=REAL; point=+0; subset=all] . n_rec', '%d')
V('nDevPins', VR2, 'row[readout=v2; row=REAL; point=+0; subset=all] . n_pins', '%,d')
V('nMovedPins', VR2, 'row[readout=v2; row=REAL; point=+0; subset=all] . n_moved', '%d')
V('nStayedPins', VR2, 'row[readout=v2; row=REAL; point=+0; subset=all] . n_stayed', '%d')
V('nLoaderDefectRecs', DEC, r'regex (\d+) of 126 development recordings, 28 objects', '%d', note='recordings hit by the loader defect (C65a V28; build W18: was a literal with an allow row)')
V('nTestRecordings', DEC, r'regex TEST \((\d+) sealed bowling recordings', '%d')
V('nFolds', DEC, r'regex gate and render-LoRA by the (\d+) layout folds', '%d')
V('nK', DEC, r'regex The K = (\d+) samples are a systematic draw', '%d')
V('nTauStep', DEC, r'regex tau grid 0\.05 \.\.\. 0\.95\s+step ([0-9.]+)\.', '%.2f')
V('nTauLo', DEC, r'regex tau grid ([0-9.]+) \.\.\. 0\.95', '%.2f')
V('nTauHi', DEC, r'regex tau grid 0\.05 \.\.\. ([0-9.]+)\s+step', '%.2f')
V('nSysCFMax', DEC, r'regex maximum H subject to F <= ([0-9.]+) on the training folds', '%.2f')
V('nCorrHalf', DEC, r"regex H' = \(hits \+ ([0-9.]+)\)/\(n_moved", '%.1f')
V('nCorrOne', DEC, r"regex /\(n_moved \+ (\d)\), F'", '%d')
V('nGOneBound', DEC, r'regex CI lower bound\s+above ([0-9.]+) on all objects AND', '%.1f')
V('nMainHitMargin', DEC, r'regex hit rate above base VACE by at least ([0-9.]+) with paired CI', '%.2f')
V('nMainFAMargin', DEC, r'regex false-alarm rate on resting objects not above the real-frames read-out rate by more than ([0-9.]+) \(point', '%.2f')
V('nGateHitMargin', DEC, r'regex hit rate not lower by more than ([0-9.]+) \(point estimate\)\.\n', '%.2f')
V('nPilotH', DEC, r'regex PILOT PASS if the per-sample hit rate with ground-truth state pictures\s+is >= ([0-9.]+)', '%.2f')
V('nPilotF', DEC, r'regex with ground-truth state pictures\s+is >= [0-9.]+ and the false-alarm rate <= ([0-9.]+)', '%.2f')
V('nHoldFrames', DEC, r'regex held on the (\d+) model\s+frames ending at the read-out frame', '%d')
V('nLoraRank', 'methods/sys_renderlora.md', r'regex LoRA r = (\d+), alpha', '%d')
V('nStepsPilot', DEC, r'regex Fixed now: fold 0 trains ([0-9,]+) steps', '%,d', note='C8c (card W3: was the superseded C8a count)')
V('nRuleCm', 'methods/rulegate.md', r'regex differs from the stored pose by at least ([0-9.]+) m in position', '%d', tf='x100')
V('nRuleDeg', 'methods/rulegate.md', r'regex or by at least (\d+) deg in rotation', '%d')
V('nCiPct', DEC, r'regex d-prime with its (\d+) % CI lower bound', '%d')
V('nWeakMargin', DEC, r'regex the third missed by <= ([0-9.]+) more', '%.2f')
V('nSchemIouRule', DEC, r'regex segmentation mask in the same frame >= ([0-9.]+) over 20', '%.2f')

# instrument: read-out v1 and v2 on real frames (decision C15, VERIFIED)
for tag, ver in (('One', 'v1 readout_rule'), ('Two', 'v2 R2-RET')):
    V('nRO%sH' % tag, RO2, 'row[version=%s] . H' % ver, '%.3f')
    V('nRO%sF' % tag, RO2, 'row[version=%s] . F' % ver, '%.3f')
    V('nRO%sD' % tag, RO2, 'row[version=%s] . dprime' % ver, '%.2f')
    V('nRO%sFloor' % tag, RO2, 'row[version=%s] . floor' % ver, '%.3f')
    V('nRO%sFP' % tag, RO2, 'row[version=%s] . fp' % ver, '%d')
V('nROTwoDLo', RO2, 'row[version=v2 R2-RET] . dprime_ci_lo', '%.2f')
V('nROTwoDHi', RO2, 'row[version=v2 R2-RET] . dprime_ci_hi', '%.2f')
CI('nRODiffD', RO2, 'row[version=v2 minus v1 (paired)]', 'dprime,dprime_ci_lo,dprime_ci_hi', '%+.3f')
V('nROMisses', RO2, 'row[version=v2 R2-RET] . fn', '%d')

# renderer checks (C10, C14; VERIFIED)
V('nGTwoRender', 'g2/g2_summary.json', 'key agree_truth_render', '%.3f')
V('nGTwoReal', 'g2/g2_summary.json', 'key agree_truth_real', '%.3f')
V('nGTwoObjects', 'g2/g2_summary.json', 'key objects_compared', '%d')
V('nGTwoScenes', 'g2/g2_summary.json', 'key scenes_rendered', '%d')
V('nGTwoCallAgree', 'g2/g2_summary.json', 'key render_vs_real_call_agreement', '%.3f')
V('nGTwoRule', DEC, r'regex per-object agreement with truth within ([0-9.]+) of the same read-out', '%.2f')
V('nSchemIou', T + 'schematic_iou.csv', 'mean rows[] . iou', '%.3f')
V('nSchemObjFrames', T + 'schematic_iou.csv', 'count rows[]', '%d')

# G1: can physics tell which objects move (state level; C4 VERIFIED, A0 values from the same table, C13)
for row, tag in (('A0', 'Azero'), ('A0FIX', 'Afix')):
    for pt, pn in (('+0', 'Zero'), ('+2', 'Two'), ('+8', 'Eight')):
        CI('nGOne%s%s' % (tag, pn), G1, 'row[row=%s; point=%s; subset=all]' % (row, pt), 'dprime,d_lo,d_hi', '%.2f')
        CI('nGOne%s%sNsm' % (tag, pn), G1, 'row[row=%s; point=%s; subset=undecided]' % (row, pt), 'dprime,d_lo,d_hi', '%.2f')
V('nGOneEightNsmMoved', G1, 'row[row=A0FIX; point=+8; subset=undecided] . n_moved', '%d')
COMB('nGOneEightNsmPins', 'sum', (G1, 'row[row=A0FIX; point=+8; subset=undecided] . n_moved'),
     (G1, 'row[row=A0FIX; point=+8; subset=undecided] . n_stayed'), '%d')
CI('nGOneFrozenTwo', G1, 'row[row=FROZEN; point=+2; subset=all]', 'dprime,d_lo,d_hi', '%.2f')
CI('nGOneFrozenTwoNsm', G1, 'row[row=FROZEN; point=+2; subset=undecided]', 'dprime,d_lo,d_hi', '%.2f')

# belief at the state level (C17 VERIFIED; C9 = SYSFIX); per-sample rates, samples 0-2, 1,007 objects
B = 'row[point=%s; pin_set=video1007; subset=all; row=%s]'
for row, tag in (('SYS_K3', 'Sys'), ('SYS-C_K3', 'SysC'), ('NAIVE_K3', 'Naive'), ('RULEGATE_K3', 'Rule'), ('SYSFIX_K3', 'Sysfix'),
                 ('NOGATEFIX_K3', 'Nogatefix')):
    for pt, pn in (('0', 'Zero'), ('2', 'Two'), ('8', 'Eight')):
        V('nB%s%sH' % (tag, pn), SB3, B % (pt, row) + ' . H', '%.3f')
        V('nB%s%sF' % (tag, pn), SB3, B % (pt, row) + ' . F', '%.3f')
        CI('nB%s%sD' % (tag, pn), SB3, B % (pt, row), 'dprime,d_lo,d_hi', '%.2f')
P = 'row[point=%s; pin_set=video1007; subset=all; diff=%s]'
for d, tag in (('SYS_K3 - NAIVE_K3', 'SysNaive'), ('SYS_K3 - RULEGATE_K3', 'SysRule'), ('SYS-C_K3 - NAIVE_K3', 'SysCNaive'), ('SYS_K3 - SYSFIX_K3', 'SysFix')):
    for pt, pn in (('0', 'Zero'), ('2', 'Two'), ('8', 'Eight')):
        # card W2: paired differences printed with all 4 stored decimals, so that no rounding of an already-rounded cell
        # (e.g. -0.0065 at +2, SYS - RULEGATE, verified record -.007) can flip a digit against the verified record
        CI('nP%s%sdH' % (tag, pn), SB3, P % (pt, d), 'dH,dH_lo,dH_hi', '%+.3f', tf='halfup3')
        CI('nP%s%sdF' % (tag, pn), SB3, P % (pt, d), 'dF,dF_lo,dF_hi', '%+.3f', tf='halfup3')
V('nStateCall', DEC, r'regex an object is "called moved" if p >= ([0-9.]+) \(video rows', '%.1f',
  note='state-row (majority) call: weighted member share >= this value (C1)')

# video rows under read-out v2 (C18 VERIFIED); per-sample rates
R = 'row[readout=v2; row=%s; point=%s; subset=all]'
for row, tag in (('REAL', 'Real'), ('BASE', 'Base'), ('LORA_D', 'Lorad'), ('FROZEN_VIDEO', 'Frozen')):
    for pt, pn in (('+0', 'Zero'), ('+2', 'Two'), ('+8', 'Eight')):
        V('nV%s%sH' % (tag, pn), VR2G, R % (row, pt) + ' . H', '%.3f')
        V('nV%s%sF' % (tag, pn), VR2G, R % (row, pt) + ' . F', '%.3f')
        CI('nV%s%sD' % (tag, pn), VR2G, R % (row, pt), 'dprime,d_lo,d_hi', '%.2f')
COMB('nMainHNeedZero', 'sum', (VR2, R % ('BASE', '+0') + ' . H'), (DEC, r'regex hit rate above base VACE by at least ([0-9.]+) with paired CI'), '%.3f')
COMB('nMainHNeedTwo', 'sum', (VR2, R % ('BASE', '+2') + ' . H'), (DEC, r'regex hit rate above base VACE by at least ([0-9.]+) with paired CI'), '%.3f')
COMB('nMainFLimit', 'sum', (VR2, R % ('REAL', '+0') + ' . F'),
     (DEC, r'regex false-alarm rate on resting objects not above the real-frames read-out rate by more than ([0-9.]+) \(point'), '%.3f')

# table rows: video rows, existing (verified) and pending (row names the scorer is expected to write; alternatives with |)
VIDEO_ROWS = [('Real', 'REAL'), ('Base', 'BASE'), ('Lorad', 'LORA_D'), ('Frozen', 'FROZEN_VIDEO'),
              ('PromptOne', 'P1|B2_P1'), ('PromptTwo', 'P2|B2_P2'), ('PromptThree', 'P3|B2_P3'),
              ('Vacefourteen', 'VACE14B|VACE_14B'), ('Cosmos', 'COSMOS2B|COSMOS_2B'),
              ('NaiveR', 'NAIVE|NAIVE_RLORA'), ('SysR', 'SYS|SYS_RLORA'), ('SysCR', 'SYS-C|SYSC_RLORA'),
              ('TzeroSys', 'T0_SYS|T0_SYS_A0'), ('GtState', 'GT_STATE|RLORA_GT')]
for tag, names in VIDEO_ROWS:
    cells = []
    for pt in ('+0', '+2'):
        r = R % (names, pt)
        cells += [(r + ' . H', '%.3f', ''), (r + ' . F', '%.3f', ''), (r + ' . dprime,d_lo,d_hi', '%.2f', 'ci')]
    ROW('nRow%s' % tag, VR2G, cells, note='video row %s, read-out v2, +0 and +2' % names)
    cells8 = [(R % (names, '+8') + ' . H', '%.3f', ''), (R % (names, '+8') + ' . F', '%.3f', ''),
              (R % (names, '+8') + ' . dprime,d_lo,d_hi', '%.2f', 'ci')]
    ROW('nRowE%s' % tag, VR2G, cells8, note='video row %s, read-out v2, +8 (secondary)' % names)

# belief table rows (state level)
for tag, row in (('Sys', 'SYS_K3'), ('SysC', 'SYS-C_K3'), ('Naive', 'NAIVE_K3'), ('Rule', 'RULEGATE_K3'), ('Sysfix', 'SYSFIX_K3')):
    cells = []
    for pt in ('0', '2'):
        r = B % (pt, row)
        cells += [(r + ' . H', '%.3f', ''), (r + ' . F', '%.3f', ''), (r + ' . dprime,d_lo,d_hi', '%.2f', 'ci')]
    ROW('nBRow%s' % tag, SB3, cells)

# does it overfit? (overfit/results via tables/ovf_summary.csv; decision C0: T1, T2c, T3 stand; run on LoRA d)
V('nOvfSharedIds', OVF, r'row[test=T1] . res ~ ^(\d+) shared ids', '%d')
V('nOvfFlags', OVF, r'row[test=T1] . res ~ (\d+) pHash flags', '%d')
V('nOvfConfirmed', OVF, r'row[test=T1] . res ~ pHash flags, (\d+) confirmed', '%d')
V('nOvfClosestMM', OVF, r'row[test=T1] . res ~ every pin within ([0-9.]+) mm \(median', '%.1f')
V('nOvfMedianMM', OVF, r'row[test=T1] . res ~ \(median ([0-9.]+) mm\)', '%.1f')
V('nOvfTwoC', OVF, r'row[test=T2c] . res ~ Brier: ([+-][0-9.]+) \[', '%+.3f')
V('nOvfTwoCLo', OVF, r'row[test=T2c] . res ~ Brier: [+-][0-9.]+ \[([+-][0-9.]+),', '%+.3f')
V('nOvfTwoCHi', OVF, r'row[test=T2c] . res ~ Brier: [+-][0-9.]+ \[[+-][0-9.]+, ([+-][0-9.]+)\]', '%+.3f')
V('nOvfTwoCRule', OVF, r'row[test=T2c] . rule ~ OVERFIT if > \+([0-9.]+) with', '%.2f')
for pt, pn in (('0', 'Zero'), ('2', 'Two'), ('8', 'Eight')):
    for test, tag in (('T3', 'Three'), ('T3b', 'ThreeB')):
        base = r'row[test=%s] . res ~ \+%s: ' % (test, pt)
        num = r'([+-][0-9.]+)'
        V('nOvf%s%s' % (tag, pn), OVF, base + num + r' \[', '%+.3f')
        V('nOvf%s%sLo' % (tag, pn), OVF, base + r'[+-][0-9.]+ \[' + num + ',', '%+.3f')
        V('nOvf%s%sHi' % (tag, pn), OVF, base + r'[+-][0-9.]+ \[[+-][0-9.]+, ' + num + r'\]', '%+.3f')
V('nOvfThreeBRule', OVF, r'row[test=T3b] . rule ~ MEMORISING if > \+([0-9.]+) with', '%.2f')
# secondary copy baseline of T3 (mean of the k nearest training recordings; overfit/STEP1_DESIGN.md), card W2 / flag E35
T3J = 'overfit/results/T3.json'
V('nOvfKfive', 'overfit/STEP1_DESIGN.md', r'regex k = (\d) \(mean of \d neighbours', '%d')
for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
    for suf, col in (('', 'diff'), ('Lo', 'lo'), ('Hi', 'hi')):
        V('nOvfKfive%s%s' % (pn, suf), T3J, 'key points.%s.lora_pins|LORA_OOV|k5.%s' % (pt, col), '%+.3f',
          note='earlier LoRA minus k=5 copy, moved Brier')

# records of the work (How You Used AI): the card and report counts were dropped (card W2: they change with every new file)

# PROBES (exploratory; decision C22; re-computed by verifier V9, reports_w/V9_verify_probes.md: items A and B CONFIRMED)
PR6 = T + 'pr6_gate_threshold.csv'
PR1 = T + 'pr1_headroom.csv'
for pt, pn in (('0', 'Zero'), ('2', 'Two')):
    for mt, mn, f in (('H', 'H', '%.3f'), ('F', 'F', '%.3f'), ('dprime', 'D', '%.2f')):
        V('nPrThr%s%s' % (pn, mn), PR6, 'row[point=%s; row=T-YOUDEN; block=all_K3_video1007; metric=%s] . value' % (pt, mt), f)
    CI('nPrSysThr%sdD' % pn, PR6, 'row[point=%s; row=SYS - T-YOUDEN; block=all_K3_video1007; metric=d_dprime]' % pt, 'value,lo,hi', '%+.2f')
    _r = 'row[point=%s; row=SYS - T-YOUDEN; block=all_K3_video1007; metric=d_dprime]' % pt
    COMB('nPrSysThr%sdDHalf' % pn, 'halfdiff', (PR6, _r + ' . hi'), (PR6, _r + ' . lo'), '%.2f',
         note='half-width of the d-prime interval, SYS - threshold on teacher (C27 wording)')
    CI('nPrSysThr%sdF' % pn, PR6, 'row[point=%s; row=SYS - T-YOUDEN; block=all_K3_video1007; metric=dF]' % pt, 'value,lo,hi', '%+.3f', tf='halfup3')
    CI('nPrSysThr%sdH' % pn, PR6, 'row[point=%s; row=SYS - T-YOUDEN; block=all_K3_video1007; metric=dH]' % pt, 'value,lo,hi', '%+.3f', tf='halfup3')
    for mt, mn, f in (('H', 'H', '%.3f'), ('F', 'F', '%.3f'), ('dprime', 'D', '%.2f')):
        V('nPrOrc%s%s' % (pn, mn), PR1, 'row[section=ladder; point=%s; subset=all; row=L2_ORACLE_GATE; K=3] . %s' % (pt, mt), f)
    V('nPrCover%s' % pn, PR1, r'regex coverage,%s,n_rec_min_mismatch_0,(\d+)' % pt, '%d', note='recordings with a member equal to the true moved vector')
V('nPrCoverZeroShare', PR1, r'regex coverage,0,share_rec_some_member_zero_mismatch,([0-9.]+)', '%.3f')
ROW('nBRowThr', PR6, [c for pt in ('0', '2') for c in (
        ('row[point=%s; row=T-YOUDEN; block=all_K3_video1007; metric=H] . value' % pt, '%.3f', ''),
        ('row[point=%s; row=T-YOUDEN; block=all_K3_video1007; metric=F] . value' % pt, '%.3f', ''),
        ('row[point=%s; row=T-YOUDEN; block=all_K3_video1007; metric=dprime] . value,lo,hi' % pt, '%.2f', 'ci'))],
    note='probe PR6: one fold-chosen threshold on the teacher share, same sampler')
ROW('nBRowOracle', PR1, [c for pt in ('0', '2') for c in (
        ('row[section=ladder; point=%s; subset=all; row=L2_ORACLE_GATE; K=3] . H' % pt, '%.3f', ''),
        ('row[section=ladder; point=%s; subset=all; row=L2_ORACLE_GATE; K=3] . F' % pt, '%.3f', ''),
        ('row[section=ladder; point=%s; subset=all; row=L2_ORACLE_GATE; K=3] . dprime,d_lo,d_hi' % pt, '%.2f', 'ci'))],
    note='probe PR1: true decision vector, same ensemble and sampler')
# card W3, item 1-2: the system's four futures, SYS-M (decision C29, C30; verifier V11). Dev, EXPLORATORY.
SF = T + 'sys_futures.csv'
for pt, pn in (('0', 'Zero'), ('2', 'Two')):
    for row, tag in (('SYS', 'Sys'), ('NAIVE', 'Naive'), ('SYS-M', 'Sysm')):
        CI('nFu%sCov%s' % (tag, pn), SF, 'row[point=%s; kind=row; row=%s; metric=cov_K4]' % (pt, row), 'value,lo,hi', '%.3f', tf='rec126')
        V('nFu%sD%s' % (tag, pn), SF, 'row[point=%s; kind=row; row=%s; metric=dprime_fut1to4] . value' % (pt, row), '%.2f')
        V('nFu%sF%s' % (tag, pn), SF, 'row[point=%s; kind=row; row=%s; metric=F_fut1to4] . value' % (pt, row), '%.3f')
    V('nFuSysDistinct%s' % pn, SF, 'row[point=%s; kind=row; row=SYS; metric=distinct_K4] . value' % pt, '%.2f')
    V('nFuSysmDistinct%s' % pn, SF, 'row[point=%s; kind=row; row=SYS-M; metric=distinct_K4] . value' % pt, '%.2f',
      note='mean number of distinct moved-object sets among the four SYS-M futures (V10 flag 4)')
    for d, tag in (('SYS-M - NAIVE', 'MN'), ('SYS-M - SYS', 'MS'), ('SYS-M - SYSMW', 'MW')):
        CI('nFu%sCov%s' % (tag, pn), SF, 'row[point=%s; kind=diff; row=%s; metric=cov_K4]' % (pt, d), 'value,lo,hi', '%+.3f', tf='rec126')
    CI('nFuMSD%s' % pn, SF, 'row[point=%s; kind=diff; row=SYS-M - SYS; metric=dprime_fut1to4]' % pt, 'value,lo,hi', '%+.2f')
    CI('nFuModesCov%s' % pn, T + 'report_extra_gate_coverage.csv', 'row[point=%s; metric=S3 - S2 cov_K4]' % pt, 'value,lo,hi',
       '%+.3f', note='V11 only; decision C30 (c)')
    V('nFuAllCov%s' % pn, T + 'pr1b_coverage.csv', 'row[section=q1; point=%s; pins=v1007; method=a; K=1000] . coverage' % pt, '%.3f', tf='rec126',
      note='all 1000 members cover the true moved vector')
V('nFuDMax', DEC, r'regex SYS-M\'s d\' over its four futures not below SYS\'s by more than ([0-9.]+) \(point', '%.2f')
# card W3 follow-up 2: PR8b 2 x 2 ablation (decision C36 (a); verifier V15). Diff rows are read by regex ('|' is in the row name).
P8B = T + 'pr8b_gate_vs_rule.csv'
for pt, pn in (('0', 'Zero'), ('2', 'Two')):
    for fam, fn in (('plain', 'Plain'), ('f1', 'Fone')):
        for cell in ('WN', 'GN'):
            V('nAb%s%s%s' % (fn, cell.title(), pn), P8B, 'row[point=%s; kind=cell; family=%s; row=%s; metric=cov_K4] . value' % (pt, fam, cell),
              '%.3f', tf='rec126')
        head = r'regex (?m)^%s,diff,%s,score\|no rule \(GN-WN\),cov_K4,' % (pt, fam)
        for suf, tail in (('', r'([-0-9.]+),'), ('Lo', r'[-0-9.]+,([-0-9.]+),'), ('Hi', r'[-0-9.]+,[-0-9.]+,([-0-9.]+),')):
            V('nAb%sScore%s%s' % (fn, pn, suf), P8B, head + tail, '%+.3f', tf='rec126')
    V('nAbRule%s' % pn, P8B, r'regex (?m)^%s,diff,plain,rule\|weights \(WR-WN\),cov_K4,([-0-9.]+),' % pt, '%.3f')
V('nAbChangedPlain', T + 'report_extra_gate_coverage.csv', 'row[point=0; metric=recordings changed plain] . value', '%d')
V('nAbChangedFone', T + 'report_extra_gate_coverage.csv', 'row[point=0; metric=recordings changed f1] . value', '%d')
# card W3 follow-up 2: PR3s latent probe (decision C36 (b); verifier V15)
P3H = T + 'pr3_latent_probe_headline.csv'
for pt, pn in (('0', 'Zero'), ('2', 'Two')):
    for q, tag in (('middle_depth.middle_step.return AUC', 'Probe'), ('C2_geometry_only AUC', 'Geom'), ('b_vae_look_latents AUC', 'Vae'),
                   ('c_teacher_share_q AUC', 'Teacher')):
        # regex: the note column holds unquoted commas, so the csv reader drops these rows
        V('nLp%s%s' % (tag, pn), P3H, r'regex (?m)^%s,%s,([0-9.]+),' % (pt, re.escape(q)), '%.3f')
    _h = r'regex (?m)^%s,middle_depth\.middle_step\.return AUC,' % pt
    V('nLpProbe%sLo' % pn, P3H, _h + r'[0-9.]+,([0-9.]+),', '%.3f')
    V('nLpProbe%sHi' % pn, P3H, _h + r'[0-9.]+,[0-9.]+,([0-9.]+),', '%.3f')
    for q, tag in (('probe - C2_geometry_only auc', 'Geom'), ('probe - b_vae_look_latents auc', 'Vae'), ('probe - c_teacher_share_q auc', 'Teacher')):
        _d = r'regex (?m)^%s,%s,' % (pt, re.escape(q))
        for suf, tail in (('', r'([-0-9.]+),'), ('Lo', r'[-0-9.]+,([-0-9.]+),'), ('Hi', r'[-0-9.]+,[-0-9.]+,([-0-9.]+),')):
            V('nLpMinus%s%s%s' % (tag, pn, suf), P3H, _d + tail, '%+.3f', tf='halfup3')
V('nLpPcs','decision.md', r'regex linear, (\d+) components, object tokens', '%d')
V('nFuFMax', DEC, r"regex its F not above SYS's by more\s+than (\.[0-9]+)\. GO", '%.2f')
# card W3, item 3: read-out audit on generated frames (C26, C31, C32; verifier V12)
RA = T + 'report_extra_readout_audit.csv'
for m, tag, f in (('val_sheets', 'Sheets', '%d'), ('val_stayed', 'Stayed', '%d'), ('val_notstayed', 'Notstayed', '%d'),
                  ('v2_agree', 'TwoAgree', '%.3f'), ('v2_kappa', 'TwoKappa', '%.3f'), ('v2_recall_stayed', 'TwoRecS', '%.3f'),
                  ('v2_recall_notstayed', 'TwoRecN', '%.3f'), ('v3_agree', 'ThreeAgree', '%.3f'), ('v3_kappa', 'ThreeKappa', '%.3f'),
                  ('v3_recall_stayed', 'ThreeRecS', '%.3f'), ('v3_recall_notstayed', 'ThreeRecN', '%.3f'),
                  ('rule_agree', 'RuleAgree', '%.2f'), ('rule_kappa', 'RuleKappa', '%.2f'), ('rule_recall', 'RuleRecall', '%.2f'),
                  ('interrater_agree', 'IrAgree', '%.3f'), ('interrater_kappa', 'IrKappa', '%.3f'), ('interrater_sheets', 'IrSheets', '%d')):
    V('nAu%s' % tag, RA, 'row[metric=%s] . value' % m, f)
# card W3 follow-up 3: read-out v4 adopted (C37; verifier V14) and the pilot under v4
R4 = T + 'report_extra_readout_v4.csv'
for m, tag, f in (('val2_sheets', 'Sheets', '%d'), ('val2_recordings', 'Recs', '%d'), ('v4_agree', 'Agree', '%.3f'),
                  ('v4_kappa', 'Kappa', '%.3f'), ('v4_recall_stayed', 'RecS', '%.3f'), ('v4_recall_notstayed', 'RecN', '%.3f'),
                  ('occluded_sheets', 'Occ', '%d'), ('v4_noocc_agree', 'NoAgree', '%.3f'), ('v4_noocc_kappa', 'NoKappa', '%.3f'),
                  ('v4_noocc_recall_stayed', 'NoRecS', '%.3f'), ('v4_noocc_recall_notstayed', 'NoRecN', '%.3f'),
                  ('v3_val2_recall_notstayed', 'ThreeRecN', '%.3f'), ('ir2_sheets', 'IrSheets', '%d'), ('ir2_kappa', 'IrKappa', '%.3f'),
                  ('v4_real_H', 'RealH', '%.4f'), ('v4_real_F', 'RealF', '%.3f'), ('v4_real_moved_share', 'RealMoved', '%.2f'),
                  ('p500_H3', 'PfiveH', '%.3f'), ('p500_F3', 'PfiveF', '%.3f'), ('p750_H3', 'PsevenH', '%.3f'),
                  ('p750_F3', 'PsevenF', '%.3f'), ('fa_500_only', 'FaFive', '%d'), ('fa_750_only', 'FaSeven', '%d'),
                  ('audit500_v4_agree', 'AuditAgree', '%.3f'), ('audit500_v4_kappa', 'AuditKappa', '%.3f')):
    V('nVf%s' % tag, R4, 'row[metric=%s] . value' % m, f)
CI('nVfRecNCi', R4, 'row[metric=v4_recall_ns_rec_ci]', 'value,lo,hi', '%.3f')
V('nVfNsRecs', R4, 'row[metric=ns_recordings] . value', '%d')
V('nVfMinutes', R4, 'row[metric=script_minutes_after_hash] . value', '%d')
CI('nVfDFthree', R4, 'row[metric=d_F3_750_500]', 'value,lo,hi', '%+.3f')
CI('nVfDHthree', R4, 'row[metric=d_H3_750_500]', 'value,lo,hi', '%+.3f')
# card W3, item 4: render-LoRA pilot at step 500 (C34; verifier V13, blind audit PA1)
PI = T + 'pilot500.csv'
V('nStepsPilotHalf', DEC, r'regex ## C34 — [^\n]*PILOT(\d+): rule numbers met', '%d', note='training step of the pilot that was read')
V('nPiRec', PI, 'row[readout=v1; row=PILOT500; point=pooled] . n_rec', '%d')
V('nPiH', PI, 'row[readout=v1; row=PILOT500; point=pooled] . H', '%.3f')
V('nPiF', PI, 'row[readout=v1; row=PILOT500; point=pooled] . F', '%.3f')
PA = T + 'report_extra_pilot500_audit.csv'
for m, tag, f in (('guard_n', 'GuardN', '%d'), ('guard_agree_v1', 'GuardAgree', '%.3f'), ('guard_kappa_v1', 'GuardKappa', '%.3f'),
                  ('guard_agree_needed', 'GuardNeed', '%.2f'), ('moved_n', 'MovedN', '%d'), ('moved_not_standing', 'MovedNotStanding', '%d'),
                  ('moved_displaced_or_lying', 'MovedDisplaced', '%d'), ('moved_gone_or_deformed', 'MovedGone', '%d'),
                  ('stayed_n', 'StayedN', '%d'), ('stayed_disturbed', 'StayedDisturbed', '%d'),
                  ('stayed_gone_or_deformed', 'StayedGone', '%d'), ('stayed_displaced', 'StayedDisplaced', '%d'),
                  ('guard_gone_max', 'GoneMax', '%.2f'), ('guard_gone_stayed', 'GoneStayed', '%.3f'), ('guard_gone_all', 'GoneAll', '%.3f')):
    V('nPi%s' % tag, PA, 'row[metric=%s] . value' % m, f)

# card W4: video rows under read-out v4 (decision C44; verifier V19; tables/video_rows_r4.csv, group ALL126, subset all).
# Only the rows C44 verified; the subset rows (VACE14B, WANI2V14B, COGVX5BI2V) are NOT registered: the text prints "pending".
VR4 = T + 'video_rows_r4.csv'
R4R = 'row[group=ALL126; readout=v4; row=%s; point=%s; subset=all]'
for tag, row in (('Real', 'REAL'), ('Base', 'BASE'), ('Lorad', 'LORA_D'), ('Frozen', 'FROZEN_VIDEO'), ('PromptOne', 'P1'),
                 ('PromptTwo', 'P2'), ('PromptThree', 'P3'), ('TzeroGt', 'T0_GT'), ('TzeroSys', 'T0_SYS'), ('TzeroNaive', 'T0_NAIVE')):
    cells = []
    for pt in ('+0', '+2'):
        r = R4R % (row, pt)
        cells += [(r + ' . H3', '%.3f', ''), (r + ' . F3', '%.3f', ''), (r + ' . d,d_lo,d_hi', '%.2f', 'ci')]
    ROW('nVfRow%s' % tag, VR4, cells, note='video row %s, read-out v4, C26a (i) scoring, +0 and +2 (C44)' % row)
    for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
        V('nVf%s%sH' % (tag, pn), VR4, R4R % (row, pt) + ' . H3', '%.3f')
        V('nVf%s%sF' % (tag, pn), VR4, R4R % (row, pt) + ' . F3', '%.3f')
        CI('nVf%s%sD' % (tag, pn), VR4, R4R % (row, pt), 'd,d_lo,d_hi', '%.2f')
V('nRendBand', DEC, r'regex ground-truth-state row each within (\.[0-9]+) of the real-frames', '%.2f', note='Renderer rule band (C39 a)')
V('nVfFLimit', VR4, R4R % ('REAL', '+0') + ' . fa_limit', '%.3f', note='Main false-alarm limit under v4: real-frames F3 + margin (C37)')
XV = T + 'report_extra_video_v4.csv'
for m, tag, f, tf in (('sys012_H3_p0', 'SysZeroH', '%.3f', ''), ('sys012_F3_p0', 'SysZeroF', '%.3f', ''),
                      ('sys012_H3_p2', 'SysTwoH', '%.3f', ''), ('sys012_F3_p2', 'SysTwoF', '%.3f', ''),
                      ('main_dd_min_p0', 'MainDdMinZero', '%+.2f', ''), ('main_dd_max_p0', 'MainDdMaxZero', '%+.2f', ''),
                      ('fa_on_moved_state_pct_p0', 'FaStateZero', '%.1f', ''), ('fa_on_moved_state_pct_p2', 'FaStateTwo', '%.1f', ''),
                      ('fa_given_stayed_state_p0', 'FaStayedZero', '%.3f', ''), ('fa_given_stayed_state_p2', 'FaStayedTwo', '%.3f', ''),
                      ('lora750_n_rec', 'LoraRec', '%d', ''),
                      ('cube_cov_p0_n', 'CubeCovZero', '%d', ''), ('cube_rec_p0', 'CubeRecZero', '%d', ''),
                      ('cube_cov_p8_n', 'CubeCovEight', '%d', ''), ('cube_drift_n', 'CubeDrift', '%d', ''),
                      ('cube_cubes', 'CubeCubes', '%d', ''), ('cube_frames_before_min', 'CubeFramesMin', '%d', ''),
                      ('cube_frames_before_max', 'CubeFramesMax', '%d', ''), ('cube_video_cond_frames', 'CubeCondFrames', '%d', '')):
    V('nX%s' % tag, XV, 'row[metric=%s] . value' % m, f, tf=tf)
for m, tag, f in (('main_dd_frozen_p2', 'MainDdFrozenTwo', '%+.2f'), ('main_dH3_p0', 'MainDhZero', '%+.3f'),
                  ('main_dH3_p2', 'MainDhTwo', '%+.3f'), ('main_dF3real_p0', 'MainDfZero', '%+.3f'),
                  ('main_dF3real_p2', 'MainDfTwo', '%+.3f'), ('gate_dF3_p0', 'GateDfZero', '%+.3f'),
                  ('gate_dH3_p0', 'GateDhZero', '%+.3f'), ('gate_dF3_p2', 'GateDfTwo', '%+.3f'), ('gate_dH3_p2', 'GateDhTwo', '%+.3f'),
                  ('lora750_moved_shown', 'LoraShown', '%.3f')):
    CI('nX%s' % tag, XV, 'row[metric=%s]' % m, 'value,lo,hi', f)
V('nXLoraGoneStayedPct', XV, 'row[metric=lora750_gone_stayed] . value', '%.1f', tf='x100', note='C40a allowed sentence: per cent')
V('nXLoraMovedGonePct', XV, 'row[metric=lora750_moved_gone] . value', '%.0f', tf='x100', note='C40a allowed sentence: per cent')
# card W5 (METHOD ORDER, decisions C48-C50). Coverage at K of the four futures, state level (sys_futures.csv; V11 / C30, C48)
for pt, pn in (('0', 'Zero'), ('2', 'Two')):
    for row, tag in (('SYS-M', 'Sysm'), ('SYSMW', 'Sysmw'), ('NAIVE', 'Naive')):
        for k in ('1', '2', '4'):
            CI('nCov%s%sK%s' % (tag, pn, {'1': 'One', '2': 'Two', '4': 'Four'}[k]), SF,
               'row[point=%s; kind=row; row=%s; metric=cov_K%s]' % (pt, row, k), 'value,lo,hi', '%.3f', tf='rec126')
# blind audit of six rows joined with truth (C45 design, C49 verified; tables/blind_audit_shares.csv by verifier V20)
BA = T + 'blind_audit_shares.csv'
for row, tag in (('REAL', 'Real'), ('BASE', 'Base'), ('T0_SYS', 'Ours'), ('P1', 'PromptOne'), ('VACE14B', 'Vacefourteen'),
                 ('COGVX5BI2V', 'Cog')):
    for truth, label, suf in (('moved', 'MOVED', 'Mv'), ('stayed', 'MOVED', 'St'), ('moved', 'GONE_ALTERED', 'GoneMv'),
                              ('stayed', 'GONE_ALTERED', 'GoneSt'), ('moved', 'v4_H3', 'Hthree'), ('stayed', 'v4_F3', 'Fthree'),
                              ('moved', 'MOVED_lying', 'Lying')):
        V('nBa%s%s' % (tag, suf), BA, 'row[row=%s; point=+0; truth=%s; label=%s] . share' % (row, truth, label), '%.3f')
    V('nBa%sRec' % tag, BA, 'row[row=%s; point=+0; truth=moved; label=MOVED] . n_recordings' % row, '%d')
    V('nBa%sObj' % tag, BA, 'row[row=%s; point=+0; truth=moved; label=MOVED] . n_objects' % row, '%d')
CI('nBaOursMvCi', BA, 'row[row=T0_SYS; point=+0; truth=moved; label=MOVED]', 'share,lo,hi', '%.3f')
V('nBaOursHitsSeen', BA, 'row[row=T0_SYS; point=+0; truth=moved; label=share_of_v4_hits_seen_moved] . share', '%.2f')
V('nBaOursLyingCount', BA, 'row[row=T0_SYS; point=+0; truth=fell; label=lying_count] . share', '%d')
V('nBaRealLyingCount', BA, 'row[row=REAL; point=+0; truth=fell; label=lying_count] . share', '%d')
V('nBaFallenCount', BA, 'row[row=REAL; point=+0; truth=fell; label=truly_fallen_count] . share', '%d')
# subset rows under v4 (C49 verified): VACE-14B +0 (all 126), CogVideoX-5B-I2V (63 recordings), Wan2.1-I2V-14B +0 (32)
for grp, row, tag, pts in (('ALL126', 'VACE14B', 'Vacefourteen', ('+0',)), ('SUB_COGVX5BI2V', 'COGVX5BI2V', 'Cog', ('+0', '+2')),
                           ('SUB_COGVX5BI2V', 'BASE', 'CogBase', ('+0', '+2')), ('SUB_WANI2V14B', 'WANI2V14B', 'Wan', ('+0',)),
                           ('SUB_WANI2V14B', 'BASE', 'WanBase', ('+0',))):
    for pt in pts:
        pn = 'Zero' if pt == '+0' else 'Two'
        r = 'row[group=%s; readout=v4; row=%s; point=%s; subset=all]' % (grp, row, pt)
        V('nSub%s%sH' % (tag, pn), VR4, r + ' . H3', '%.3f')
        V('nSub%s%sF' % (tag, pn), VR4, r + ' . F3', '%.3f')
        CI('nSub%s%sD' % (tag, pn), VR4, r, 'd,d_lo,d_hi', '%.2f')
        V('nSub%s%sRec' % (tag, pn), VR4, r + ' . n_rec', '%d')
# card W6: appearance repair by the base video model, training-free (decision C55, verifier V22; not adopted).
# Blind audit on true states (tables/rv2_audit_shares.csv) and read-out v4 side (tables/rv2_probe.csv).
RVA = T + 'rv2_audit_shares.csv'
RVP = T + 'rv2_probe.csv'
for row, tag in (('T0_GT', 'None'), ('RV2_s01', 'One'), ('RV2_s02', 'Two'), ('RV2_s03', 'Three')):
    V('nRvPlaus%s' % tag, RVA, 'row[row=%s; point=+0; truth=clip; label=frame_plausible_photo] . share' % row, '%d')
    V('nRvMinor%s' % tag, RVA, 'row[row=%s; point=+0; truth=clip; label=frame_minor_artefacts] . share' % row, '%d')
    V('nRvBroken%s' % tag, RVA, 'row[row=%s; point=+0; truth=clip; label=frame_broken] . share' % row, '%d')
    V('nRvMv%s' % tag, RVA, 'row[row=%s; point=+0; truth=moved; label=MOVED] . share' % row, '%.3f')
    V('nRvGone%s' % tag, RVA, 'row[row=%s; point=+0; truth=moved; label=GONE_ALTERED] . share' % row, '%.3f')
    V('nRvStSeen%s' % tag, RVA, 'row[row=%s; point=+0; truth=stayed; label=STAYED] . share' % row, '%.3f')
    V('nRvLying%s' % tag, RVA, 'row[row=%s; point=+0; truth=fell; label=lying_count] . share' % row, '%d')
V('nRvFallen', RVA, 'row[row=T0_GT; point=+0; truth=fell; label=truly_fallen_count] . share', '%d')
V('nRvClips', RVA, 'row[row=T0_GT; point=+0; truth=clip; label=frame_broken] . n_recordings', '%d')
for row, tag in (('RV2_s01', 'One'), ('RV2_s02', 'Two'), ('RV2_s03', 'Three'), ('RV2_s05', 'Five'), ('RV2_s07', 'Seven')):
    for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
        V('nRvH%s%s' % (tag, pn), RVP, 'row[readout=v4; row=%s; point=%s] . H' % (row, pt), '%.3f')
        V('nRvF%s%s' % (tag, pn), RVP, 'row[readout=v4; row=%s; point=%s] . F' % (row, pt), '%.3f')

# scorer files of card S4 (R1, R2, R3, ablations). tables/R1_which_objects_fall.csv exists (12:28 ET) but no decision-log
# section records it as verified yet. Card W5 rule: verified results only. Set S4_R1_VERIFIED = True once the log records the
# verification; until then the row selector names a group that does not exist, so the row prints "pending" (marked placeholder).
# Header checked 12:30 ET: point,group,row,...,H3,...,F3,...,dprime,d_lo,d_hi; point values '+0'/'+2', group ALL126.
# Note: a wrong column name fails the build; a wrong row or point value only leaves the row "pending" (silent).
S4_R1_VERIFIED = True   # card W7: decision C57 / C57a (verifier V24) records R1, R2, R3, ablations as verified (14:50 ET)
# build W16 (C65b item 1, C67 A): the POST-FIX development tables are the result of record; unaffected rows are equal in both
# sets (V33 anchors: 149 rows, max difference 0). The pre-fix tables stay in tables/ as the record.
PF = T + 'postfix/'
R1F = PF + 'R1_which_objects_fall.csv'
_g1 = 'ALL126' if S4_R1_VERIFIED else 'NOT_VERIFIED_YET'


def _r1row(name, grp, row, pts=('+0', '+2')):
    ROW(name, R1F, [c for pt in pts for c in (
        ('row[point=%s; group=%s; row=%s] . H3' % (pt, grp, row), '%.3f', ''),
        ('row[point=%s; group=%s; row=%s] . F3' % (pt, grp, row), '%.3f', ''),
        ('row[point=%s; group=%s; row=%s] . dprime,d_lo,d_hi' % (pt, grp, row), '%.2f', 'ci'))],
        note='R1 row (card W7, C57)')


_r1row('nRoneMethod', _g1, 'METHOD')
# card W7: every R1 row (tables/R1_which_objects_fall.csv, verified C57/C57a)
for grp, row, tag in (('ALL126', 'REAL', 'Real'), ('ALL126', 'FROZEN_VIDEO', 'Frozen'), ('ALL126', 'BASE', 'Base'),
                      ('ALL126', 'BASE_K4', 'BaseKfour'), ('ALL126', 'LORA_D', 'Lorad'), ('ALL126', 'P1', 'PromptOne'),
                      ('ALL126', 'P2', 'PromptTwo'), ('ALL126', 'P3', 'PromptThree'), ('ALL126', 'NAIVE', 'Naive'),
                      ('ALL126', 'LTXV4', 'Ltx'), ('STATE', 'METHOD_STATE', 'MethodState'),
                      ('STATE', RULEGATE_ROW, 'Rulegate'), ('STATE', 'NAIVE_STATE', 'NaiveState'),
                      ('STATE_FELL', 'METHOD_STATE_FELL', 'MethodFell'), ('STATE_FELL', 'NAIVE_STATE_FELL', 'NaiveFell'),
                      ('STATE_FELL', RULEGATE_ROW + '_FELL', 'RulegateFell'), ('ALL126', 'VACE14B', 'Vacefourteen'),
                      ('SUB_COGVX5BI2V', 'COGVX5BI2V', 'Cog'), ('SUB_COGVX5BI2V', 'BASE', 'CogBase')):
    _r1row('nRo' + tag, grp, row)
    for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
        r = 'row[point=%s; group=%s; row=%s]' % (pt, grp, row)
        V('nRo%s%sH' % (tag, pn), R1F, r + ' . H3', '%.3f')
        V('nRo%s%sF' % (tag, pn), R1F, r + ' . F3', '%.3f')
        CI('nRo%s%sD' % (tag, pn), R1F, r, 'dprime,d_lo,d_hi', '%.2f')
# card W11 (C58b): the corrected-pin rule gate stays as a labelled extra row of the extended report
if RULEGATE_ROW != 'RULEGATE':
    _r1row('nRoRulegateFix', 'STATE', 'RULEGATE')
    _r1row('nRoRulegateFixFell', 'STATE_FELL', 'RULEGATE_FELL')
    for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
        CI('nRoRulegateFixFell%sD' % pn, R1F, 'row[point=%s; group=STATE_FELL; row=RULEGATE_FELL]' % pt,
           'dprime,d_lo,d_hi', '%.2f')
for grp, row, tag in (('SUB_WANI2V14B', 'WANI2V14B', 'Wan'), ('SUB_WANI2V14B', 'BASE', 'WanBase')):
    _r1row('nRo' + tag, grp, row, pts=('+0',))
for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
    r = 'row[point=%s; group=ALL126; row=METHOD]' % pt
    V('nRoMethod%sH' % pn, R1F, r + ' . H3', '%.3f')
    V('nRoMethod%sF' % pn, R1F, r + ' . F3', '%.3f')
    CI('nRoMethod%sD' % pn, R1F, r, 'dprime,d_lo,d_hi', '%.2f')
    CI('nRoMethodMinusFrozen%sD' % pn, R1F, 'row[point=%s; group=ALL126; row=FROZEN_VIDEO]' % pt,
       'M_minus_row_dd,dd_lo,dd_hi', '%.2f')
    for row, tag in (('METHOD', 'Method'), ('REAL', 'Real'), ('BASE', 'Base'), ('P1', 'PromptOne'), ('VACE14B', 'Vacefourteen')):
        if pt == '+0':   # the blind audit exists at +0 only
            V('nRoBlind%s%s' % (tag, pn), R1F, 'row[point=%s; group=ALL126; row=%s] . blind_shown_moved' % (pt, row), '%.3f')
    V('nRoSlideMethod%sPct' % pn, R1F, 'row[point=%s; group=LIMIT; row=LIMIT_METHOD_MOVED_NOT_FELL] . H3' % pt, '%.0f',
      tf='x100')
    V('nRoSlideReal%sPct' % pn, R1F, 'row[point=%s; group=LIMIT; row=LIMIT_REAL_MOVED_NOT_FELL] . H3' % pt, '%.0f',
      tf='x100')
V('nRoCogRec', R1F, 'row[point=+0; group=SUB_COGVX5BI2V; row=COGVX5BI2V] . n_rec', '%d')
V('nRoWanRec', R1F, 'row[point=+0; group=SUB_WANI2V14B; row=WANI2V14B] . n_rec', '%d')
# card W8: whole-frame realism of each row's OWN return frames (tables/blind_frame_classes.csv; producer-checked, verifier
# pending). Switch OFF: no macro is written and body.tex prints the true-state sentence (\ifdefined\nFcOursPlaus ... \else).
# Set FRAME_CLASSES_VERIFIED = True once the decision log records the verification; nothing else needs to change.
FRAME_CLASSES_VERIFIED = True  # card W9: verified by V24c (decision C57d)
if FRAME_CLASSES_VERIFIED:
    FCF = T + 'blind_frame_classes.csv'
    for row, tag in (('T0_SYS', 'Ours'), ('REAL', 'Real'), ('VACE14B', 'Vacefourteen'), ('P1', 'PromptOne'),
                     ('BASE', 'Base')):
        for col, cn in (('plausible', 'Plaus'), ('minor', 'Minor'), ('broken', 'Broken'), ('n_clips', 'Clips')):
            V('nFc%s%s' % (tag, cn), FCF, 'row[row=%s] . %s' % (row, col), '%d')
# R2 coverage@K (tables/R2_coverage.csv, verified C57/C57a)
R2F = PF + 'R2_coverage.csv'
for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
    for row, tag in (('METHOD', 'MethodPic'), ('SYS-M', 'MethodState'), ('SYSMW', 'NoGate'), ('NAIVE_STATE', 'Naive'),
                     (RULEGATE_ROW, 'Rulegate'), ('BASE', 'Base'), ('LTXV4', 'Ltx'), ('NAIVE', 'NaivePic')):
        for k, kn in (('1', 'One'), ('4', 'Four')):
            CI('nRt%s%sK%s' % (tag, pn, kn), R2F, 'row[point=%s; row=%s; K=%s]' % (pt, row, k), 'coverage,lo,hi', '%.3f',
               tf='rec126')
    for row, tag, k in (('FROZEN_VIDEO', 'Frozen', '1'), ('REAL', 'Real', '1'), ('UPPER_BOUND', 'Upper', '1000'),
                        ('LTXV4', 'LtxKTwo', '2')):
        CI('nRt%s%s' % (tag, pn), R2F, 'row[point=%s; row=%s; K=%s]' % (pt, row, k), 'coverage,lo,hi', '%.3f', tf='rec126')
    CI('nRtMethodPicMinusBase%s' % pn, R2F, 'row[point=%s; row=BASE; K=4]' % pt, 'M_picture_minus_row,pdiff_lo,pdiff_hi',
       '%.3f', tf='rec126')
# R3 (tables/R3_looks_real_stays_honest.csv, verified C57/C57a)
R3F = PF + 'R3_looks_real_stays_honest.csv'
for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
    for grp, row, tag in (('ALL126', 'METHOD', 'Method'), ('ALL126', 'NAIVE', 'Naive'), ('ALL126', 'BASE', 'Base'),
                          ('ALL126', 'LTXV4', 'Ltx'), ('ALL126', 'FROZEN_VIDEO', 'Frozen'),
                          ('SUB_COGVX5BI2V', 'COGVX5BI2V', 'Cog')):
        V('nRh%s%sF' % (tag, pn), R3F, 'row[point=%s; group=%s; row=%s] . F3' % (pt, grp, row), '%.3f')
    for row, tag in (('NAIVE', 'Naive'), ('LTXV4', 'Ltx'), ('BASE', 'Base')):
        CI('nRhMinus%s%s' % (tag, pn), R3F, 'row[point=%s; group=ALL126; row=%s]' % (pt, row), 'M_minus_row_dF3,dF3_lo,dF3_hi',
           '%.3f')
# ablations (tables/ablations.csv, verified C57; +8 pictures and K = 1 vs 4 were checked as point estimates by V24)
ABF = PF + 'ablations.csv'   # its render-LoRA rows CV750_* are labelled PRE-FIX in the table itself
for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
    CI('nAbLora%sD' % pn, ABF, 'row[point=%s; row=CV750_SYS; metric=d]' % pt, 'value,lo,hi', '%.2f')
    CI('nAbLora%sF' % pn, ABF, 'row[point=%s; row=CV750_SYS; metric=F3]' % pt, 'value,lo,hi', '%.3f')
    CI('nAbLoraMinus%sD' % pn, ABF, 'row[point=%s; row=CV750_SYS; metric=method minus row dd]' % pt, 'value,lo,hi', '%.2f')
    CI('nAbFoneState%sD' % pn, ABF, "row[point=%s; level=state; row=SYS-M; metric=d' future 1 minus mean of 4]" % pt,
       'value,lo,hi', '%.2f')
    CI('nAbFonePic%sD' % pn, ABF, 'row[point=%s; row=METHOD_K4; metric=dd future 1 minus mean of 4]' % pt, 'value,lo,hi', '%.2f')
    CI('nAbRuleMinus%sD' % pn, ABF, "row[point=%s; row=%s; metric=method minus row d']" % (pt, RULEGATE_ROW), 'value,lo,hi', '%.2f')
    CI('nAbNaiveMinus%sD' % pn, ABF, "row[point=%s; level=picture + v4; ablation=no gate (naive physics, same renderer); "
       "row=NAIVE; metric=method minus row d']" % pt, 'value,lo,hi', '%.2f')
    CI('nAbBaseMinus%sD' % pn, ABF, "row[point=%s; row=BASE; metric=method minus row d']" % pt, 'value,lo,hi', '%.2f')
V('nAbMethodEightD', ABF, 'row[point=+8; level=picture + v4; row=METHOD; metric=d] . value', '%.2f')
V('nAbNaiveEightD', ABF, 'row[point=+8; level=picture + v4; row=NAIVE; metric=d] . value', '%.2f')

# build W17 (C68, verifier V34 part 1): second set-up, cube stacks, state level, development part (tables/cube2_state_rows.csv)
C2 = T + 'cube2_state_rows.csv'
_c2 = 'row[point=%s; row=%s]'
V('nCubeRecs', C2, _c2 % ('2', 'CUBE-METHOD') + ' . n_usable', '%d')
CI('nCubeSOne', C2, _c2 % ('2', 'CUBE-METHOD'), 'S1_dprime_und,S1_lo,S1_hi', '%.2f')
CI('nCubeSTwo', C2, _c2 % ('2', 'CUBE-METHOD'), 'S2_minus_frozen,S2_lo,S2_hi', '%+.3f', tf='halfup3')
CI('nCubeSThree', C2, _c2 % ('2', 'CUBE-METHOD'), 'S3_minus_naive,S3_lo,S3_hi', '%+.3f', tf='halfup3')
for row, tag in (('CUBE-METHOD', 'Method'), ('FROZEN', 'Frozen'), ('SYSMW', 'NoGate'), ('CLIM', 'Clim'), ('NAIVE', 'Naive')):
    for pt, pn in (('2', 'Two'), ('0', 'Zero')):
        V('nCubeCov%s%s' % (tag, pn), C2, _c2 % (pt, row) + ' . cov4', '%.3f')
        V('nCubeCov%s%sPct' % (tag, pn), C2, _c2 % (pt, row) + ' . cov4', '%.0f', tf='x100')
_d68 = r'regex (?m)^- Drift numbers printed beside the result \(C64b\): '
V('nCubeDriftNsmTwo', DEC, _d68 + r'at-rest cubes not seen moving, mover held ([0-9.]+) % \(\+2\)', '%.1f')
V('nCubeDriftNsmEight', DEC, _d68 + r'at-rest cubes not seen moving, mover held [0-9.]+ % \(\+2\), ([0-9.]+) % \(\+8\)', '%.1f')
V('nCubeDriftAllTwo', DEC, _d68 + r'.*?all cubes, mover held ([0-9.]+) % / [0-9.]+ %', '%.1f')
V('nCubeDriftAllEight', DEC, _d68 + r'.*?all cubes, mover held [0-9.]+ % / ([0-9.]+) %', '%.1f')
V('nCubeDriftLitTwo', DEC, _d68 + r'.*?literal bar \(all cubes, mover removed\) ([0-9.]+) % / [0-9.]+ %', '%.1f')
V('nCubeDriftLitEight', DEC, _d68 + r'.*?literal bar \(all cubes, mover removed\) [0-9.]+ % / ([0-9.]+) %', '%.1f')
V('nCubeDriftBar', DEC, _d68 + r'.*?\(bar (\d+) %, met as amended\)', '%d')
V('nCubeShapeFar', DEC, _d68 + r'.*?limits: (\d+) of \d+ shape centres more than', '%d')
V('nCubeShapeAll', DEC, _d68 + r'.*?limits: \d+ of (\d+) shape centres more than', '%d')
V('nCubeShapeMm', DEC, _d68 + r'.*?shape centres more than (\d+) mm from the first look pose', '%d')
V('nCubeNaiveOwnDraw', DEC, r"regex naive's own K = 1 draw would give (-\.[0-9]+)\)", '%+.3f')
V('nCubeDriftOffMoverTwo', DEC, r'regex at-rest cubes not resting on the mover,\s+mover removed ([0-9.]+) % at \+2', '%.1f')
V('nCubeDriftOffMoverEight', DEC, r'regex at-rest cubes not resting on the mover,\s+mover removed [0-9.]+ % at \+2 and ([0-9.]+) % at \+8', '%.1f')


# build W16: post-fix comparisons read from cells V33 recomputed (R1 / R3 method-minus-row columns, R2 state differences)
for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
    CI('nRoBaseMinus%sD' % pn, R1F, 'row[point=%s; group=ALL126; row=BASE]' % pt, 'M_minus_row_dd,dd_lo,dd_hi', '%.2f',
       note='no physics: d-prime method minus base VACE (V33 item 2)')
    CI('nRoNaiveFellMinus%sD' % pn, R1F, 'row[point=%s; group=STATE_FELL; row=NAIVE_STATE_FELL]' % pt,
       'M_minus_row_dd,dd_lo,dd_hi', '%.2f', note='fell, state: d-prime method minus naive (+0 = prereg D1, V33 item 5)')
    for row, tag in (('NAIVE_STATE', 'Naive'), ('SYSMW', 'NoGate'), (RULEGATE_ROW, 'Rulegate')):
        for k, kn in (('1', 'One'), ('4', 'Four')):
            CI('nRtStateMinus%s%sK%s' % (tag, pn, kn), R2F, 'row[point=%s; row=%s; K=%s]' % (pt, row, k),
               'M_state_minus_row,diff_lo,diff_hi', '%+.3f', tf='rec126')
# build W16 (C65b item 1): before / after table of the extended version, from tables/postfix/prefix_vs_postfix.csv. Its keys
# contain '|', so the cells are read by regex on the raw line.
PVP = PF + 'prefix_vs_postfix.csv'
for row, tag in (('METHOD', 'Method'), ('NAIVE', 'Naive')):
    for pt, pn in (('+0', 'Zero'), ('+2', 'Two')):
        for tab, key, col, cn, f in (('R1_which_objects_fall', '%s|ALL126|%s' % (pt, row), 'H3', 'H', '%.3f'),
                                     ('R1_which_objects_fall', '%s|ALL126|%s' % (pt, row), 'F3', 'F', '%.3f'),
                                     ('R1_which_objects_fall', '%s|ALL126|%s' % (pt, row), 'dprime', 'D', '%.2f'),
                                     ('R2_coverage', '%s|%s|4' % (pt, row), 'coverage', 'Cov', '%.3f')):
            head = r'regex (?m)^cell,%s\.csv,%s,%s,' % (tab, re.escape(key), col)
            tf = 'rec126' if cn == 'Cov' else ''
            V('nPp%s%s%sPre' % (tag, pn, cn), PVP, head + r'([-0-9.]+),[-0-9.]+,', f, tf=tf)
            V('nPp%s%s%sPost' % (tag, pn, cn), PVP, head + r'[-0-9.]+,([-0-9.]+),', f, tf=tf)

# build W16, TEST (C67 C): pre-registered conditions, development values (post-fix dry run on all 126 development recordings,
# tables/postfix/hypotheses_dry_TEST_hypotheses.csv, V33 item 5) and, ONLY when the sealed run's three files exist, its values.
DRY = PF + 'hypotheses_dry_TEST_hypotheses.csv'
TEST_CONDS = (('A1', 'Aone', '%+.2f'), ('A3', 'Athree', '%+.2f'), ('A4', 'Afour', '%+.3f'), ('B1', 'Bone', '%+.3f'),
              ('B2', 'Btwo', '%+.3f'), ('C3', 'Cthree', '%+.3f'), ('C5', 'Cfive', '%+.3f'))
for cid, tag, f in TEST_CONDS:
    # coverage differences (B) are multiples of 1/126 on the 126 development recordings: exact share, as for R2 (card W3)
    V('nTeDev%s' % tag, DRY, 'row[id=%s] . stat' % cid, f, tf='rec126' if cid.startswith('B') else '',
      note='development value (126 recordings, post-fix), C67 C')
V('nTeHMargin', DEC, r'regex \(c\) H3\(method\) - H3\(BASE seed 0\) >= (\.[0-9]+) with its interval above 0 \[dev', '%.2f',
  note='R1 (c) hit-rate gap of the pre-registration (C67 C)')


def _test_files():
    d = SW.TEST_HYP_DIR
    fs = [os.path.join(d, n) for n in ('TEST_hypotheses.csv', 'dev_vs_this.csv', 'verdict.txt')]
    if not all(os.path.isfile(x) for x in fs):
        return None
    v = open(fs[2]).read()
    words = {}
    for r in ('R1', 'R2', 'R3'):
        m = re.search(r'(?m)^%s: (GO|WEAK-GO|NO-GO|INCONCLUSIVE|VOID)\s*$' % r, v)
        if not m:   # all three files exist but the verdict is unreadable: never print "not available" then
            raise SystemExit('TEST files exist in %s but verdict.txt has no readable %s line' % (d, r))
        words[r] = m.group(1)
    return fs, words


TEST = _test_files()

# build W17 (C67c, C67e): the TEST population = the sealed ids that pass the registered curve-set rule. Read ONLY when the
# eligibility phase has written its two files next to the hypotheses folder (test_run/inputs/); never created here.
ELIG_DIR = os.path.join(os.path.dirname(SW.TEST_HYP_DIR.rstrip('/')), 'inputs')


def _elig_files():
    fs = [os.path.join(ELIG_DIR, n) for n in ('DONE_eligibility.json', 'curve_excluded.json')]
    if not all(os.path.isfile(x) for x in fs):
        return None
    done, exc = (json.load(open(x)) for x in fs)
    if done.get('n_eligible') != exc.get('n_eligible') or done.get('n_ids') != exc.get('n_ids'):
        raise SystemExit('eligibility files disagree in %s' % ELIG_DIR)
    return fs, exc


ELIG = _elig_files()


def TXT(name, src, sel, fn, note=''):
    REG.append(dict(kind='TXT', name=name, src=src, sel=sel, fmt='', tf='', fn=fn, pending_ok=False, note=note))

if ELIG:
    _efs, _exc = ELIG
    _esrc = os.path.relpath(ELIG_DIR, OO)
    _cnt = _exc.get('counts', {})
    _known = {'t_turn exclusion': 'Tturn', 'look missing': 'Look', 'fewer than 1 frame after t_turn + 8': 'Frames',
              'data missing': 'Missing'}
    _other = sum(v for k, v in _cnt.items() if k not in _known)
    if _other:
        raise SystemExit('curve_excluded.json has an exclusion reason the report does not name: %s' % _cnt)
    TXT('nTeElN', _esrc + '/curve_excluded.json', 'key n_eligible', lambda: dict(value=str(int(_exc['n_eligible'])), raw=str(_exc['n_eligible']), flag=''))
    TXT('nTeElIds', _esrc + '/curve_excluded.json', 'key n_ids', lambda: dict(value=str(int(_exc['n_ids'])), raw=str(_exc['n_ids']), flag=''))
    for k, tag in _known.items():
        TXT('nTeElEx' + tag, _esrc + '/curve_excluded.json', 'key counts.' + k,
            (lambda k: (lambda: dict(value=str(int(_cnt.get(k, 0))), raw=str(_cnt.get(k, 0)), flag='')))(k))
    # build W18 (V38 Part 3): the t_turn count lumps two reasons; print them apart from the per-id reasons ('excluded')
    _sub = {'t_turn exclusion: contact at or before t_turn': 'Contact', 't_turn exclusion: mover is a large object': 'Large'}
    _subn = {k: sum(1 for v in _exc.get('excluded', {}).values() if v == k) for k in _sub}
    _tt = sum(1 for v in _exc.get('excluded', {}).values() if v.startswith('t_turn exclusion'))
    if _tt != sum(_subn.values()) or _tt != int(_cnt.get('t_turn exclusion', 0)):
        raise SystemExit('curve_excluded.json: t_turn sub-reasons %s do not add up to counts %s' % (_subn, _cnt))
    for k, tag in _sub.items():
        TXT('nTeElEx' + tag, _esrc + '/curve_excluded.json', 'count excluded[*] == "%s"' % k,
            (lambda k: (lambda: dict(value=str(_subn[k]), raw=str(_subn[k]), flag='')))(k))


if TEST:
    _tfs, _words = TEST
    _hyp = {r['id']: r for r in csv.DictReader(open(_tfs[0]))}
    _dvt = {r['id']: r for r in csv.DictReader(open(_tfs[1]))}
    _src = os.path.relpath(SW.TEST_HYP_DIR, OO)

    def _res(cid, f):
        def fn():
            r = _hyp.get(cid)
            if not r or r.get('status') != 'OK' or not r.get('stat') or not r.get('lo') or not r.get('hi'):
                return dict(value='void', raw=str(r and r.get('status')), flag='')
            vs = [_num(r[c]) for c in ('stat', 'lo', 'hi')]
            other = _dvt.get(cid, {}).get('this_run_stat', '')
            flag = '' if not other or _num(other) == vs[0] else 'MISMATCH dev_vs_this.csv'
            vs = [_te_exact(cid, c, v, f) for c, v in zip(('stat', 'lo', 'hi'), vs)]
            return dict(value='%s [%s, %s]' % tuple(_fmt(v, f) for v in vs), raw='/'.join(map(str, vs)), flag=flag)
        return fn

    # build W18 (V38 Part 3): TEST_hypotheses.csv stores 4 decimals; a cell on a rounding half for the printed format
    # (B1 0.1915, C5 -0.5765) was rounded a second time (half-even) and printed one unit off. Such a cell is resolved to its
    # exact share from the counts in data.json, as card W3 does for the development rows (rec126): coverage = k / n_rec
    # (stat and bounds: shares of recordings), F3 difference = k / n resting objects, H3 difference = k / n moved objects
    # (stat only: bootstrap bounds are not multiples of an object count). A half that cannot be resolved stops the build.
    _tdata = json.load(open(os.path.join(SW.TEST_HYP_DIR, 'data.json')))

    def _te_count(point, moved):
        objs = _tdata['points'][point.lstrip('+')]['objects']
        return sum(1 for o in objs if o[2] == moved)

    def _te_exact(cid, col, v, f):
        if not _halfway(v, f):
            return v
        r = _hyp[cid]
        if cid.startswith('B'):
            n = int(r['n_rec'])
        elif col == 'stat' and (cid.startswith('C') or cid in ('EX6', 'EX7', 'EX8', 'EX9')):
            n = _te_count(r['point'], 0)
        elif col == 'stat' and cid == 'A4':
            n = _te_count(r['point'], 1)
        else:
            raise SystemExit('TEST cell %s.%s = %s sits on a rounding half for %s and has no count to resolve it' % (cid, col, v, f))
        k = (v * n).to_integral_value()
        exact = k / Decimal(n)
        assert abs(exact - v) <= Decimal('0.00005'), (cid, col, v, k, n)
        TIES.append('%s row[id=%s] . %s = %s resolved from counts: %s/%s = %s' % (_src + '/TEST_hypotheses.csv', cid, col, v, k, n, exact))
        return exact

    def _stat(cid, f):   # build W18: point value only (EX rows: where the method loses on TEST)
        def fn():
            r = _hyp.get(cid)
            if not r or r.get('status') != 'OK' or not r.get('stat'):
                return dict(value='void', raw=str(r and r.get('status')), flag='')
            v = _te_exact(cid, 'stat', _num(r['stat']), f)
            return dict(value=_fmt(v, f), raw=str(v), flag='')
        return fn

    def _pass(cid):
        def fn():
            r = _hyp.get(cid)
            if not r or r.get('status') != 'OK':
                return dict(value='void', raw=str(r and r.get('status')), flag='')
            return dict(value={'True': 'pass', 'False': 'fail'}.get(r.get('passed'), 'void'), raw=r.get('passed'), flag='')
        return fn

    for cid, tag, f in TEST_CONDS:
        TXT('nTeRes%s' % tag, _src + '/TEST_hypotheses.csv', 'row[id=%s] . stat,lo,hi' % cid, _res(cid, f))
        TXT('nTePass%s' % tag, _src + '/TEST_hypotheses.csv', 'row[id=%s] . passed' % cid, _pass(cid))
    # build W18 (C69): where the method loses on TEST: F3 method - base seed 0 at +0 (EX6); d' frozen video - method at +2 (EX1)
    for cid, tag, f in (('EX6', 'ExSix', '%.3f'), ('EX1', 'ExOne', '%.2f')):
        TXT('nTeStat%s' % tag, _src + '/TEST_hypotheses.csv', 'row[id=%s] . stat' % cid, _stat(cid, f))
    for r, tag in (('R1', 'One'), ('R2', 'Two'), ('R3', 'Three')):
        TXT('nTeVerdict%s' % tag, _src + '/verdict.txt', '%s: word' % r,
            (lambda w: (lambda: dict(value=w, raw=w, flag='')))(_words[r]))
    if ELIG:
        def _miss():
            n = int(_exc['n_eligible'])
            recs = [int(r['n_rec']) for r in _hyp.values() if r.get('kind') == 'hypothesis' and str(r.get('n_rec', '')).isdigit()]
            if not n or not recs or min(recs) > n:
                return dict(value='void', raw='%s / %s' % (n, recs and min(recs)), flag='CHECK n_rec above eligible')
            v = Decimal(n - min(recs)) * 100 / Decimal(n)
            return dict(value=_fmt(v, '%.0f'), raw='%d of %d' % (n - min(recs), n), flag='')
        TXT('nTeMissPct', _src + '/TEST_hypotheses.csv', 'eligible minus the smallest n_rec of the hypothesis rows, per cent', _miss)
    TXT('nTeRecs', _src + '/TEST_hypotheses.csv', 'row[id=A1] . n_rec',
        lambda: dict(value=_hyp['A1']['n_rec'] if _hyp.get('A1', {}).get('n_rec', '').isdigit() else 'void',
                     raw=_hyp.get('A1', {}).get('n_rec', ''), flag=''))


# cube_stacks physics (C38; verifier V16): +8 d-prime from tables/cube_physics.csv
CP = T + 'cube_physics.csv'
CI('nCubeDEight', CP, 'row[point=8; subset=all; method=CUBE-PHYS]', 'dprime,d_lo,d_hi', '%.2f')
CI('nCubeDEightNsm', CP, 'row[point=8; subset=undecided; method=CUBE-PHYS]', 'dprime,d_lo,d_hi', '%.2f')
V('nCubeNsmN', CP, 'row[point=8; subset=undecided; method=CUBE-PHYS] . n_objects', '%d')
V('nCubeNsmMoved', CP, 'row[point=8; subset=undecided; method=CUBE-PHYS] . n_moved', '%d')
# card W12 (C62, verifier V27): cube_stacks video-only rows, DESCRIPTIVE (tables/cube_rows_score.csv ee4afde7; read-out v4,
# all cubes, development recordings only). The paired d-prime differences of sentence (b) are not table cells yet: they are
# allow rows checked against the C62 text in tables/report_extra_constants.csv until the scorer adds the paired columns.
CRS = T + 'cube_rows_score.csv'
for row, tag in (('REAL', 'Real'), ('TIER0_GT_CUBE', 'Render'), ('BASE_CUBE', 'Base'), ('FROZEN_VIDEO_CUBE', 'Held')):
    ROW('nCrRow' + tag, CRS, [c for pt in ('0', '2', '8') for c in (
        ('row[point=%s; subset=all; readout=v4; row=%s] . H3' % (pt, row), '%.3f', ''),
        ('row[point=%s; subset=all; readout=v4; row=%s] . F3' % (pt, row), '%.3f', ''),
        ('row[point=%s; subset=all; readout=v4; row=%s] . dprime,d_lo,d_hi' % (pt, row), '%.2f', 'ci'))],
        note='cube row (card W12, C62)')
    for pt, pn in (('0', 'Zero'), ('2', 'Two'), ('8', 'Eight')):
        r = 'row[point=%s; subset=all; readout=v4; row=%s]' % (pt, row)
        V('nCr%s%sD' % (tag, pn), CRS, r + ' . dprime', '%.2f')
        V('nCr%s%sF' % (tag, pn), CRS, r + ' . F3', '%.3f')
        V('nCr%s%sRec' % (tag, pn), CRS, r + ' . n_rec', '%d')
# card W13 (scorer S6, table 4ad079b5): paired differences and the real frames on the render's own recordings
for pt, pn in (('0', 'Zero'), ('2', 'Two'), ('8', 'Eight')):
    r = 'row[point=%s; subset=all; readout=v4; row=TIER0_GT_CUBE]' % pt
    V('nCrRealSame%sRec' % pn, CRS, r + ' . real_n_rec_same', '%d')
    V('nCrRealSame%sH' % pn, CRS, r + ' . real_H_same_recs', '%.3f')
    V('nCrRealSame%sF' % pn, CRS, r + ' . real_F_same_recs', '%.3f')
    V('nCrRealSame%sD' % pn, CRS, r + ' . real_dprime_same_recs', '%.2f')
    if pt == '8':
        ROW('nCrRowRealSame', CRS, [c for p in ('0', '2', '8') for c in (
            ('row[point=%s; subset=all; readout=v4; row=TIER0_GT_CUBE] . real_H_same_recs' % p, '%.3f', ''),
            ('row[point=%s; subset=all; readout=v4; row=TIER0_GT_CUBE] . real_F_same_recs' % p, '%.3f', ''),
            ('row[point=%s; subset=all; readout=v4; row=TIER0_GT_CUBE] . real_dprime_same_recs' % p, '%.2f', ''))],
            note='real frames on the render rows recordings (card W13)')
    if pt != '0':
        CI('nCrBaseMinusHeld%sD' % pn, CRS, 'row[point=%s; subset=all; readout=v4; row=BASE_CUBE - FROZEN_VIDEO_CUBE; '
           'diff=*]' % pt, 'diff,diff_lo,diff_hi', '%.2f')
COMB('nCrRenderZeroHBelowReal', 'diff', (CRS, 'row[point=0; subset=all; readout=v4; row=REAL] . H3'),
     (CRS, 'row[point=0; subset=all; readout=v4; row=TIER0_GT_CUBE] . H3'), '%.2f', note='card W12, C62 (a)')


# ---------------------------------------------------------------- constants csv
def constants():
    out, allow = [], []
    extra = OO + '/tables/report_extra_constants.csv'          # card W3: allowed strings added in a new file
    rows = list(csv.DictReader(open(OO + '/' + CONST)))
    if os.path.exists(extra):
        rows += [r for r in csv.DictReader(open(extra)) if r['kind'] == 'allow']
    for r in rows:
        if r['regex']:
            path = os.path.normpath(os.path.join(OO, r['source_file']))
            found = re.findall(r['regex'], open(path).read(), re.M)
            ok = (bool(found) and _num(found[0]) == _num(r['value'])) if r['kind'] == 'macro' else bool(found)
        else:
            ok = True
        out.append((r, ok))
        if r['kind'] == 'macro':
            V(r['name'], CONST, 'row[name=%s] . value' % r['name'], '%,d' if int(r['value']) >= 1000 else '%d', note=r['note'] + '; checked against ' + r['source_file'])
        else:
            allow.append(r['value'])
    return out, allow


# ---------------------------------------------------------------- build / write / check
def build():
    names = [e['name'] for e in REG]
    assert len(names) == len(set(names)), 'duplicate macro names'
    for n in names:
        assert re.match(r'^n[A-Z][A-Za-z]*$', n), 'bad macro name ' + n
    vals = {}
    for e in REG:
        try:
            v = evaluate(e)
            v.setdefault('flag', '')
            vals[e['name']] = v
        except Exception as ex:
            raise SystemExit('FAILED %s (%s | %s): %r' % (e['name'], e['src'], e['sel'], ex))
    return vals


def numbers_tex(vals):
    head = ('% Generated by code/report_numbers.py from tables/*.csv and the files named in tables/report_numbers_provenance.csv.\n'
            '% Do not edit; rerun the script. \\m = minus sign.\n\\providecommand{\\m}{\\textminus{}}\n'
            + '% card W10 (C58): rule-gate label, from code/rulegate_switch.py (row ' + RULEGATE_ROW + ')\n'
            + '\\providecommand{\\RuleGateNote}{' + RULEGATE_NOTE + '}\n'
            + '\\newif\\ifRuleGateFix\\RuleGateFix' + ('true' if RULEGATE_NOTE else 'false') + '\n'
            + '% build W16: switches from code/report_switches.py; TestAvailable = the sealed run\'s three files exist\n'
            + '\\newif\\ifPostfixExtraVerified\\PostfixExtraVerified' + ('true' if SW.POSTFIX_EXTRA_VERIFIED else 'false') + '\n'
            + '\\newif\\ifCubeState\\CubeState' + ('true' if SW.CUBE_STATE_RESULT else 'false') + '\n'
            + '\\newif\\ifTestAvailable\\TestAvailable' + ('true' if TEST else 'false') + '\n'
            + '\\newif\\ifTestElig\\TestElig' + ('true' if ELIG else 'false') + '\n'
            + '\\newif\\ifCubeSealed\\CubeSealed' + ('true' if SW.CUBE_SEALED else 'false') + '\n')
    return head + ''.join('\\newcommand{\\%s}{%s}\n' % (e['name'], vals[e['name']]['value']) for e in REG)


def write(vals):
    open(NUMBERS, 'w').write(numbers_tex(vals))
    with open(PROV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['macro', 'value', 'source_file', 'selector', 'format', 'transform', 'source_cell', 'flag', 'note'])
        for e in REG:
            v = vals[e['name']]
            w.writerow(['\\' + e['name'], v['value'], e['src'], e['sel'], e['fmt'], e['tf'], v['raw'], v['flag'], e['note']])


NUM = re.compile(r'\d+(?:[.,]\d+)*')
STRIP = [r'(?<!\\)%.*', r'\\definecolor\{[^}]*\}\{[^}]*\}\{[^}]*\}', r'\\(?:cite|citep|citet|ref|label|includegraphics|input|bibliography|bibliographystyle|usepackage|'
         r'documentclass|eqref|newcommand|providecommand|def|url|href|setlength|vspace|hspace|arraystretch)\s*(?:\[[^\]]*\])?\{[^{}]*\}',
         r'\\begin\{(?:tabular|tabular\*|table|table\*|figure|figure\*)\}(?:\[[^\]]*\])?(?:\{(?:[^{}]|\{[^{}]*\})*\})?',
         r'\\multicolumn\{\d+\}', r'\\cmidrule(?:\([lr]+\))?\{[^}]*\}', r'[0-9.]+\\(?:textwidth|linewidth|columnwidth|textheight)',
         r'\{-?[0-9.]+\s*(?:pt|em|ex|mm|cm|in)\}', r'\\(?:paperID|confName|confYear)\b.*', r'\\[A-Za-z]+']


def scan():
    bad = []
    _, allow = CONSTS
    for d in TEXDIRS:
        for f in sorted(glob.glob(d + '/*.tex')):
            if f == NUMBERS:
                continue
            for i, line in enumerate(open(f).read().split('\n'), 1):
                s = line
                for rx in STRIP:
                    s = re.sub(rx, ' ', s)
                for a in sorted(allow, key=len, reverse=True):
                    s = s.replace(a, ' ')
                for m in NUM.finditer(s):
                    bad.append('%s:%d  %r  in: %s' % (os.path.relpath(f, OO), i, m.group(), line.strip()[:120]))
    return bad


def check(vals):
    bad = False
    print('== (a) numbers.tex current')
    if not os.path.exists(NUMBERS) or open(NUMBERS).read() != numbers_tex(vals):
        bad = True
        old = {}
        if os.path.exists(NUMBERS):
            for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{(.*)\}\n', open(NUMBERS).read()):
                old[m.group(1)] = m.group(2)
        for e in REG:
            if old.get(e['name']) != vals[e['name']]['value']:
                print('  MISMATCH \\%s: file %r, sources %r' % (e['name'], old.get(e['name']), vals[e['name']]['value']))
        print('FAIL: numbers.tex is stale or missing; rerun code/report_numbers.py')
    else:
        print('  current (%d macros)' % len(REG))
    print('== (b) constants csv')
    for r, ok in CONSTS[0]:
        if not ok:
            bad = True
            print('  FAIL constant %s %r not found in %s' % (r['name'] or r['value'], r['value'], r['source_file']))
    print('  %d constants checked' % len(CONSTS[0]))
    print('== (c) numeric literals in the .tex files')
    lits = scan()
    for b in lits:
        print('  LITERAL ' + b)
    bad |= bool(lits)
    print('  %d unexplained literal(s)' % len(lits))
    pend = [e['name'] for e in REG if vals[e['name']]['flag']]
    print('rounding ties (cells exactly on a half):')
    for t in sorted(set(TIES)):
        print('  ' + t)
    print('pending or partly pending macros: %d (%s)' % (len(pend), ', '.join(pend)))
    print('CHECK ' + ('FAILED' if bad else 'PASSED'))
    return 1 if bad else 0


CONSTS = constants()

if __name__ == '__main__':
    vals = build()
    if '--check' in sys.argv:
        sys.exit(check(vals))
    write(vals)
    pend = [e['name'] for e in REG if vals[e['name']]['flag']]
    print('wrote %s (%d macros) and %s; pending: %s' % (NUMBERS, len(REG), PROV, ', '.join(pend) or 'none'))
    for t in sorted(set(TIES)):
        print('  tie: ' + t)
