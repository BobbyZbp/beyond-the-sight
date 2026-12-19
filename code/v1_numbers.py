"""Paper v1: every number in the body text of report/v1/main.tex comes from a project result file through this script.

    python3 -I code/v1_numbers.py           -> report/v1/numbers.tex (one \\newcommand per registry entry)
                                               tables/v1_numbers_provenance.csv (macro, value, source, selector, format, transform)
    python3 -I code/v1_numbers.py --check   -> (a) round trip: main.tex with its macros expanded == logs/v1_main_before_numbers.tex,
                                                   except the \\input{numbers.tex} line and the macros named in INTENTIONAL;
                                               (b) scan of the body for numeric literals that remain: each must be
                                                   ALLOWED-STRUCTURAL (pattern rules) or UNSOURCED (explicit table with a reason);
                                               (c) numbers.tex on disk is current; abstract <= 200 words. Exit 1 on any failure.

No value is typed in this file. The registry names a source file (relative to OO), a selector, a format and an optional transform;
the value is read at run time.

Selector language
  CSV    row[col=val; col=val] . column            exactly one row must match
         row[...] . column ~ REGEX                  one capture group applied to that cell
         count rows[col=val]                        number of matching rows ('count rows[]' = all data rows)
         distinct(column)[i]                        i-th smallest distinct numeric value of a column
         max rows[col=val] . column                 largest value of a column over the matching rows
         (lines starting with '#' are skipped; the first other line is the header; a row with more fields than the
          header has an unquoted comma in its first column, e.g. tables/g0a.csv, and the surplus is folded back into
          that column; rows with fewer fields, e.g. the second block of es_dependence.csv, are skipped)
  JSON   key a.b.c                                  key path; list indices are integers ('w.1')
         mean key a.*.c                             mean over the '*' level
  JSONL  count lines[key=val]                       over all files matching the (glob) source
         line[key=val] . key                        exactly one line must match
  TEXT   count lines                                non-empty lines
  CODE   regex PATTERN                              one capture group; every match in the file must give the same text
Transforms: x100 (share -> percent); sum / diff / ratio / ratio_x100 over two selectors (first, second).
Formats: %.3f  %+.3f (sign always shown)  %d  %,d (thousands comma). A minus sign is written as the paper's \\m macro.
Rounding: exact decimal arithmetic on the text of the source cell, round-half-even. A source cell that sits exactly on a
rounding half (e.g. a CSV cell 0.0585 printed at 3 decimals) is a HALF-WAY case: if the entry names a higher-precision file
('hp') for the same quantity, that file decides; otherwise the half-even result is used and the case is listed.
"""
import csv
import glob
import json
import os
import re
import sys
from decimal import Decimal, ROUND_HALF_EVEN

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
MAIN = OO + '/report/v1/main.tex'
BACKUP = OO + '/logs/v1_main_before_numbers.tex'
NUMBERS = OO + '/report/v1/numbers.tex'
PROV = OO + '/tables/v1_numbers_provenance.csv'

REG = []


def V(name, src, sel, fmt, tf='', hp=None, note=''):
    """One macro: value at (src, sel), printed with fmt after transform tf. hp = (src, sel) higher-precision twin."""
    REG.append(dict(name=name, src=src, sel=sel, fmt=fmt, tf=tf, hp=hp, note=note))


def CI(name, src, row, cols, fmt, hp=None, note=''):
    """Three macros name, nameLo, nameHi from one CSV row (cols = 'mean,lo,hi' column names) or one JSON object."""
    for suf, col, k in zip(('', 'Lo', 'Hi'), cols.split(','), ('mean', 'lo', 'hi')):
        sel = row + ' . ' + col if row.startswith('row[') else row + '.' + col
        V(name + suf, src, sel, fmt, hp=(hp[0], hp[1] + '.' + k) if hp else None, note=note)


def COMB(name, tf, a, b, fmt, note=''):
    """One macro from two cells: tf in sum, diff, ratio, ratio_x100. a, b = (src, sel)."""
    REG.append(dict(name=name, src=a[0] + ' ; ' + b[0], sel=a[1] + ' ; ' + b[1], fmt=fmt, tf=tf, hp=None, note=note, parts=(a, b)))


T = 'tables/'
PD, RBP, RR, VVR = T + 'paired_differences.csv', T + 'rows_by_point.csv', T + 'rank_reversal.csv', T + 'video_vs_readout.csv'
OP, RK, LF, JP, JS = T + 'overprediction_p8_survivors.csv', T + 'rank_14b_p0.csv', T + 'lora_full.csv', T + 'joint_paired.csv', T + 'joint_scores.csv'
DEC, SYN = 'logs/decisions.json', 'T3/lora_full_synth_real.csv'
LCFG, LFIN, LLOG = 'jobs/run_lora/f0/adapter/config.json', 'jobs/run_lora/f0/adapter/FINISHED', 'jobs/run_lora/f0/adapter/train_rank0.jsonl'
D3 = 'mean_a_minus_b,ci_lo,ci_hi'

# ---------------------------------------------------------------- protocol constants (read from code or result files)
V('nLookFramesShort', 'code/score.py', r'regex LOOK = \{0: (\d+), 2: \d+, 8: \d+\}', '%d', note='frames seen at look +0')
V('nLookFramesMid', 'code/score.py', r'regex LOOK = \{0: \d+, 2: (\d+), 8: \d+\}', '%d', note='frames seen at look +2')
V('nLookFramesLong', 'code/score.py', r'regex LOOK = \{0: \d+, 2: \d+, 8: (\d+)\}', '%d', note='frames seen at look +8')
V('nMovedDispCm', 'code/sensitivity_outcome.py', r'regex if D == ([0-9.]+) and T == [0-9.]+: ', '%d', tf='x100',
  note='registered displacement threshold, metres x100 = cm (the golden-check branch of the sensitivity script)')
V('nFellTiltDeg', 'code/sensitivity_outcome.py', r'regex if D == [0-9.]+ and T == ([0-9.]+): ', '%d', note='registered tilt threshold, degrees')
V('nParticles', T + 'g0d.csv', 'row[row=A0; point=0] . N_values', '%d', note='samples per forecast, A0 (STEPB2M rows hold the same value)')
V('nOutsideDraws', 'code/score.py', r'regex def outside\(Pm, Qm, w, truth, ks, item, m=(\d+)\)', '%d')
V('nOutsideIdealNum', 'code/score.py', r'regex ideal=(\d+) / \d+', '%d')
V('nOutsideIdealDen', 'code/score.py', r'regex ideal=\d+ / (\d+)', '%d')
COMB('nCiLevelPct', 'diff', ('code/score.py', r'regex float\(np\.mean\(v\)\), float\(np\.percentile\(bs, [0-9.]+\)\), float\(np\.percentile\(bs, ([0-9.]+)\)\), bs'),
     ('code/score.py', r'regex float\(np\.mean\(v\)\), float\(np\.percentile\(bs, ([0-9.]+)\)\), float\(np\.percentile\(bs, [0-9.]+\)\), bs'), '%d',
     note='CI level in percent = upper minus lower bootstrap percentile in score.ci()')
V('nDevRecordings', RBP, 'row[point=0; subset=all; row=FROZEN] . n_rec', '%d', note='also g0c_real.csv recordings, rank_14b_p0.csv n_rec')
V('nDevPins', RBP, 'row[point=0; subset=all; row=FROZEN] . n_pins', '%,d')
V('nSurvivorPinsLong', RBP, 'row[point=8; subset=undecided; row=FROZEN] . n_pins', '%d', note="subset 'undecided' = survivors (code/score.py)")
V('nSamePlaceMM', 'code/ovf_t1.py', r'regex SAME_MM, HAM = ([0-9.]+), \d+', '%.0f', note="same-place rule of the layout folds, as re-implemented by the leakage audit")
COMB('nCubeUsable', 'sum', ('cube/split_dev.txt', 'count lines'), ('cube/split_test_SEALED.txt', 'count lines'), '%d',
     note='dev + sealed scene ids (cube/PROTOCOL.md: 190 in index.jsonl); only the line count of the sealed list is read')
V('nCubeSealed', 'cube/split_test_SEALED.txt', 'count lines', '%d', note='only the line count of the sealed list is read')
V('nCubeRecordingsShort', T + 'cube_rows.csv', 'row[point=0; split=all; method=FROZEN; metric=moved] . n_rec', '%d')
V('nCubeRecordingsLong', T + 'cube_rows.csv', 'row[point=8; split=all; method=FROZEN; metric=moved] . n_rec', '%d')

# ---------------------------------------------------------------- LORA-OOV settings and rule thresholds
V('nLoraRank', LCFG, 'key rank', '%d')
V('nLoraSeed', LCFG, 'key seed', '%d')
V('nLoraSteps', LFIN, 'key steps', '%d', note='fold 0; folds 1-4 hold the same value')
V('nLoraWidth', 'code/train_lora.py', r'regex H, W = \d+, (\d+)', '%d')
V('nLoraHeight', 'code/train_lora.py', r'regex H, W = (\d+), \d+', '%d')
V('nLoraTurnStride', 'code/train_lora.py', r'regex for le in range\(3, nf - 6, (\d+)\)', '%d')
V('nLoraGapMin', 'code/train_lora.py', r'regex gap = srng\.randint\((\d+), \d+\)', '%d')
V('nLoraGapMax', 'code/train_lora.py', r'regex gap = srng\.randint\(\d+, (\d+)\)', '%d')
V('nLoraWindows', 'jobs/run_lora/f0/adapter/train_rank*.jsonl', 'count lines[event=step]', '%,d', note='fold 0, step events over the four GPU ranks')
COMB('nLoraWindowSharePct', 'ratio_x100', ('jobs/run_lora/f0/adapter/train_rank*.jsonl', 'count lines[event=step]'), (LLOG, 'line[event=lora] . candidates'), '%.1f',
     note='fold 0 (folds 1, 3, 4 equal; fold 2 has fewer candidates and gives 6.7)')
COMB('nLoraDrawsPerRecording', 'ratio', ('jobs/run_lora/f0/adapter/train_rank*.jsonl', 'count lines[event=step]'), (LLOG, 'line[event=lora] . scenes'), '%.0f',
     note='fold 0: windows drawn / training recordings')
V('nLoraRuleWorseMargin', 'code/lora_full.py', r"regex W1 = w1a\['mean'\] <= ([0-9.]+) and", '%.2f', note='W1: LoRA - strongest baseline, mean')
V('nLoraRuleBelowMargin', 'code/lora_full.py', r"regex and w1b\['hi'\] < (-[0-9.]+)", '%.2f', note='W1: LoRA - plain video, CI upper end')
V('nLoraRuleBelowMarginAbs', 'code/lora_full.py', r"regex and w1b\['hi'\] < -([0-9.]+)", '%.2f', note='magnitude of the same constant, for the math-mode $-0.01$ in the figure caption')
V('nLoraRuleEarlyMargin', 'code/lora_full.py', r'regex ps\.append\(\(1 \+ np\.sum\(bs >= ([0-9.]+)\)\)', '%.2f', note='W2 non-inferiority margin')
CI('nRealVsFrozenLong', SYN, 'row[test=W1_vs_strongest; point=8]', 'diff,lo,hi', '%.3f', note='read-out on real frames in place of LoRA, minus persistence, +8 all-pin moved Brier')
CI('nRealVsPlainLong', SYN, 'row[test=W1_vs_base; point=8]', 'diff,lo,hi', '%+.4f', note='read-out on real frames in place of LoRA, minus plain video')

# ---------------------------------------------------------------- pose-level win rule, mechanism rule, overfit rules
V('nPoseRuleFellMargin', 'code/score.py', r"regex ok1 = c1\['hi'\] < (-[0-9.]+); weak1", '%.2f')
V('nPoseRuleMovedMargin', 'code/score.py', r"regex ok2 = c2\['mean'\] <= ([0-9.]+); ok3", '%.2f')
V('nPoseRuleEarlyMargin', 'code/score.py', r"regex ps\.append\(\(1 \+ np\.sum\(bs >= ([0-9.]+)\)\) / \(1 \+ len\(bs\)\)\); tests\.append\(\('\+%d' % p, key, r\)\)", '%.2f')
V('nPoseRuleEnergyBound', 'code/score.py', r'regex ok=bool\(hi < (\d+) and abs\(oe', '%d')
V('nMechRuleMoversMargin', 'code/score.py', r'regex mv is not None and mv <= ([0-9.]+)', '%.2f')
V('nMechRuleCiBound', 'code/score.py', r"regex a0o and pr\['hi'\] < (\d+) and mv", '%d')
V('nGvidRuleMargin', 'code/gvid.py', r'regex p_noninf=float\(\(1 \+ np\.sum\(bs >= ([0-9.]+)\)\)', '%.2f')
V('nOvfSmallFitRule', 'code/ovf_t2c.py', r'regex ov = d\.mean\(\) > ([0-9.]+) and lo > 0', '%.2f')
V('nOvfMemoriseRule', 'code/ovf_t3.py', r'regex memorising=m > ([0-9.]+) and lo > 0', '%.2f')
V('nRollingCap', 'code/t1_units.py', r"regex '--rolling-max', '([0-9.]+)'", '%.3f', note='A0FIX variant')
V('nFailRuleProb', 'code/failure_panels.py', r"regex o\['split'\] == 'undecided' and o\['outcome'\] == 0 and q is not None and q >= ([0-9.]+):", '%.1f')

# ---------------------------------------------------------------- instrument checks (Gate 0) and audits
V('nGateLabelAgree', T + 'g0b.csv', 'row[quantity=share_agree] . value', '%.3f')
V('nReadoutAccReal', T + 'g0c_real.csv', 'row[quantity=accuracy] . value', '%.3f')
V('nReadoutAccVae', T + 'g0c_vae.csv', 'row[quantity=accuracy] . value', '%.3f')
V('nAuditSmallKappa', T + 'audit_f1p8_agreement.csv', 'row[labeller=agreement; label=kappa_5class] . share', '%.2f')
V('nAuditLargeKappa', T + 'audit_w14b_agreement.csv', 'row[labeller=agreement; label=kappa_6class] . share', '%.2f')
V('nAuditSmallUnits', T + 'audit_f1p8_units.csv', 'count rows[]', '%d')
V('nAuditSmallMovedUnits', T + 'audit_f1p8.csv', 'row[group=M; label=ARTIFACT] . n', '%d')
V('nAuditSmallArtifact', T + 'audit_f1p8.csv', 'row[group=M; label=ARTIFACT] . count', '%d')
V('nAuditSmallStill', T + 'audit_f1p8.csv', 'row[group=M; label=STILL] . count', '%d')
COMB('nAuditSmallRigid', 'sum', (T + 'audit_f1p8.csv', 'row[group=M; label=DISPLACED] . count'), (T + 'audit_f1p8.csv', 'row[group=M; label=FELL] . count'), '%d',
     note='rigid motion = DISPLACED + FELL')
V('nAuditLargeMovedUnits', T + 'audit_w14b.csv', 'row[group=M; label=FELL] . n', '%d', note='audit_w14b_primary.csv is identical')
COMB('nAuditLargeRigid', 'sum', (T + 'audit_w14b.csv', 'row[group=M; label=DISPLACED] . count'), (T + 'audit_w14b.csv', 'row[group=M; label=FELL] . count'), '%d',
     note='falling or sliding = FELL + DISPLACED (audit_w14b_primary.csv is identical)')

# ---------------------------------------------------------------- rank reversal at +8
CI('nRankMoversLearned', RR, 'row[point=8; score=movers_only; row=STEPB2M]', 'mean,ci_lo,ci_hi', '%.3f')
V('nRankMoversLearnedFirstPct', RR, 'row[point=8; score=movers_only; row=STEPB2M] . p_rank1', '%.0f', tf='x100')
CI('nRankMoversFrozen', RR, 'row[point=8; score=movers_only; row=FROZEN]', 'mean,ci_lo,ci_hi', '%.3f')
CI('nRankAllFrozen', RR, 'row[point=8; score=all_object; row=FROZEN]', 'mean,ci_lo,ci_hi', '%.3f', note='also rows_by_point.csv 8/all/FROZEN')
V('nRankAllFrozenFirstPct', RR, 'row[point=8; score=all_object; row=FROZEN] . p_rank1', '%.1f', tf='x100')
CI('nRankAllLearned', RR, 'row[point=8; score=all_object; row=STEPB2M]', 'mean,ci_lo,ci_hi', '%.3f', note='also rows_by_point.csv 8/all/STEPB2M')
V('nReadoutRealBrier', VVR, 'row[point=8; split=all] . realframe_brier_moved', '%.3f',
  note='same value at every look; also v1_video_ci.csv READOUT-REAL and rank_14b_p0.csv brier_all_object READOUT-REAL')

# ---------------------------------------------------------------- over-animation by the simulators (+8 survivors)
CI('nSurvMovedFrozenMinusAzero', PD, 'row[point=8; subset=undecided; target=moved; a=FROZEN; b=A0]', D3, '%.3f', hp=(DEC, 'key F2.moved'))
CI('nSurvFellFrozenMinusAzero', PD, 'row[point=8; subset=undecided; target=fell; a=FROZEN; b=A0]', D3, '%.3f', hp=(DEC, 'key F2.fell'))
CI('nSurvMovedFrozenMinusLearned', PD, 'row[point=8; subset=undecided; target=moved; a=FROZEN; b=STEPB2M]', D3, '%.3f')
CI('nSurvFellFrozenMinusLearned', PD, 'row[point=8; subset=undecided; target=fell; a=FROZEN; b=STEPB2M]', D3, '%.3f')
CI('nOverAzero', OP, 'row[row=A0]', 'mean_overprediction,ci_lo,ci_hi', '%+.3f')
V('nOverAzeroPlain', OP, 'row[row=A0] . mean_overprediction', '%.3f', note='same cell as nOverAzero, printed without sign')
CI('nOverLearned', OP, 'row[row=STEPB2M]', 'mean_overprediction,ci_lo,ci_hi', '%+.3f')
CI('nOverOracle', OP, 'row[row=ORACLE]', 'mean_overprediction,ci_lo,ci_hi', '%+.3f')

# ---------------------------------------------------------------- VACE-1.3B through the read-out (four seeds)
V('nReallyMovedPins', VVR, 'row[point=0; split=all] . n_really_moved', '%d')
V('nVideoRecallShort', VVR, 'row[point=0; split=all] . video_recall_moved', '%.3f', note='pooled over pins; also logs/decisions.json F1.recall_p0.VIDEO')
V('nRealRecallShort', VVR, 'row[point=0; split=all] . realframe_recall_moved', '%.3f', note='pooled over pins; also readout_instrument.csv, g0c_real.csv recall_moved')
V('nAzeroRecallShort', DEC, 'key F1.recall_p0.A0', '%.3f', note='pooled over pins; no tables/*.csv holds it (rank_14b_p0.csv has the per-recording mean 0.5232)')
CI('nRealMinusVideoRecallShort', DEC, 'key F1.same_instrument_p0.diff_readout_minus_video', 'mean,lo,hi', '%+.3f', note='no tables/*.csv holds it')
V('nVideoRecallMidSurv', VVR, 'row[point=2; split=survivors] . video_recall_moved', '%.3f')
V('nRealRecallMidSurv', VVR, 'row[point=2; split=survivors] . realframe_recall_moved', '%.3f')
V('nVideoMeanLongMovers', VVR, 'row[point=8; split=movers] . video_mean_p', '%.3f')
V('nRealCallLongMovers', VVR, 'row[point=8; split=movers] . realframe_call_rate', '%.3f')
V('nVideoMeanLongSurv', VVR, 'row[point=8; split=survivors] . video_mean_p', '%.3f')
V('nRealCallLongSurv', VVR, 'row[point=8; split=survivors] . realframe_call_rate', '%.3f')
CI('nVideoMinusRealLongSurv', VVR, 'row[point=8; split=survivors]', 'diff_video_minus_realframe,ci_lo,ci_hi', '%+.3f')
V('nTrueRateLongSurv', VVR, 'row[point=8; split=survivors] . real_rate', '%.3f')

# ---------------------------------------------------------------- VACE-14B (seeds 0-1, per-recording means)
R14 = 'row[score=recall_moved (movers-only); row=%s]'
S14 = 'row[score=call_rate_on_stayed; row=%s]'
B14 = 'row[score=brier_all_object; row=%s]'
CI('nLargeRecallShort', RK, R14 % 'VIDEO-14B_s0-1', 'mean,ci_lo,ci_hi', '%.3f')
V('nRealRecallShortPerRec', RK, R14 % 'READOUT-REAL' + ' . mean', '%.3f')
V('nSmallRecallShortTwoSeed', RK, R14 % 'VIDEO-1.3B_s0-1' + ' . mean', '%.3f')
V('nLargeStayedCallShort', RK, S14 % 'VIDEO-14B_s0-1' + ' . mean', '%.3f')
V('nRealStayedCallShortPerRec', RK, S14 % 'READOUT-REAL' + ' . mean', '%.3f')
V('nSmallStayedCallShortTwoSeed', RK, S14 % 'VIDEO-1.3B_s0-1' + ' . mean', '%.3f')
CI('nLargeBrierShort', RK, B14 % 'VIDEO-14B_s0-1', 'mean,ci_lo,ci_hi', '%.3f')
V('nFrozenBrierShortReadable', RK, B14 % 'FROZEN' + ' . mean', '%.3f', note='persistence on the 1,007 readable pins (main_table.csv has 0.4190 on 1,008 pins)')
V('nSmallBrierShortTwoSeed', RK, B14 % 'VIDEO-1.3B_s0-1' + ' . mean', '%.3f')
P8 = 'row[quantity=a_survivors_14B_vs_REAL]'
V('nLargeLongRecordings', T + 'video14b_p8.csv', P8 + ' . n_rec', '%d')
V('nLargeLongSurvPins', T + 'video14b_p8.csv', P8 + ' . n_pins', '%d')
V('nLargeLongSurvCall', T + 'video14b_p8.csv', P8 + ' . mean_a', '%.3f')
V('nRealLongSurvCallSubset', T + 'video14b_p8.csv', P8 + ' . mean_b', '%.3f')
CI('nLargeMinusRealLongSurv', T + 'video14b_p8.csv', P8, 'diff,lo,hi', '%+.3f')

# ---------------------------------------------------------------- LORA-OOV (seeds 0-2)
V('nVideoReadablePins', T + 'v1_video_ci.csv', 'row[row=LORA-OOV; point=0] . n_pins', '%,d')
V('nLoraRecallShort', LF, 'row[test=sec_recall; point=0] . mean_a', '%.3f')
V('nPlainRecallShort', LF, 'row[test=sec_recall; point=0] . mean_b', '%.3f')
V('nLoraRealRecallShort', T + 'lora_full_real.csv', 'row[quantity=recall; point=0] . real_frame_readout', '%.3f')
CI('nLoraRecallGainShort', LF, 'row[test=sec_recall; point=0]', 'diff,lo,hi', '%.3f', note='W3_recall_really_moved holds the same numbers with the sign of the gap convention')
V('nPlainSurvCallLong', LF, 'row[test=W3_survivor_moved_call; point=8] . mean_b', '%.3f')
V('nLoraSurvCallLong', LF, 'row[test=W3_survivor_moved_call; point=8] . mean_a', '%.3f')
V('nLoraRealSurvCallLong', LF, r'row[test=W3_survivor_moved_call; point=8] . extra ~ real=([0-9.]+)', '%.3f')
V('nPlainStayedCallShort', LF, 'row[test=sec_stayed_call; point=0] . mean_b', '%.3f')
V('nLoraStayedCallShort', LF, 'row[test=sec_stayed_call; point=0] . mean_a', '%.3f')
CI('nLoraStayedRiseShort', LF, 'row[test=sec_stayed_call; point=0]', 'diff,lo,hi', '%+.3f')
V('nLoraRealStayedCallShort', T + 'lora_full_real.csv', 'row[quantity=stayed_call; point=0] . real_frame_readout', '%.3f')
CI('nLoraBrierDiffShort', LF, 'row[test=sec_brier_vs_base; point=0]', 'diff,lo,hi', '%+.4f')
CI('nLoraBrierDiffMid', LF, 'row[test=sec_brier_vs_base; point=2]', 'diff,lo,hi', '%+.4f')
CI('nLoraBrierDiffLong', LF, 'row[test=sec_brier_vs_base; point=8]', 'diff,lo,hi', '%+.4f', note='W1_vs_base holds the same numbers')
CI('nLoraVsFrozenLong', LF, 'row[test=W1_vs_strongest; point=8]', 'diff,lo,hi', '%+.3f', note='also T2/scores/decision_d_full.json W1.vs_strongest')

# ---------------------------------------------------------------- the repairs table
CI('nEgbLearnedEnergyShort', JP, 'row[point=0; row=EGB-L_s0; minus=STEPB2M]', 'mean_diff,ci_lo,ci_hi', '%+.3f', hp=(DEC, 'key M_EGB-L.joint_at_0_and_2.EGB-L_s0|+0.es_diff'))
CI('nCmrTeacherEnergyShort', JP, 'row[point=0; row=CMR-T_s0; minus=A0]', 'mean_diff,ci_lo,ci_hi', '%+.3f')
CI('nCmrLearnedEnergyShort', JP, 'row[point=0; row=CMR-L_s0; minus=STEPB2M]', 'mean_diff,ci_lo,ci_hi', '%+.3f')
V('nCmrTeacherMovedLong', PD, 'row[point=8; subset=all; target=moved; a=CMR-T_s0; b=FROZEN] . mean_a_minus_b', '%+.3f')
CI('nCmrTeacherFellLong', PD, 'row[point=8; subset=all; target=fell; a=CMR-T_s0; b=CLIMRANK]', D3, '%.3f', note='CLIMRANK = strongest fell baseline at +8')
V('nCmrLearnedMovedLong', PD, 'row[point=8; subset=all; target=moved; a=CMR-L_s0; b=FROZEN] . mean_a_minus_b', '%+.4f')
V('nOutsideTeacherLong', JS, 'row[point=8; row=A0] . outside_rate', '%.3f')
V('nOutsideCmrTeacherLong', JS, 'row[point=8; row=CMR-T_s0] . outside_rate', '%.3f')
V('nOutsideLearnedLong', JS, 'row[point=8; row=STEPB2M] . outside_rate', '%.3f', hp=('T2/scores/joint_p8.json', 'mean key rows.STEPB2M.*.outside'))
V('nOutsideCmrLearnedLong', JS, 'row[point=8; row=CMR-L_s0] . outside_rate', '%.3f')
CI('nTselEnergyShort', JP, 'row[point=0; row=TSEL_s0; minus=A0]', 'mean_diff,ci_lo,ci_hi', '%+.3f')
CI('nTselEnergyLong', JP, 'row[point=8; row=TSEL_s0; minus=A0]', 'mean_diff,ci_lo,ci_hi', '%.3f')
V('nStackMovedLong', PD, 'row[point=8; subset=all; target=moved; a=STACK_s0; b=FROZEN] . mean_a_minus_b', '%+.4f')
CI('nStackEnergyShort', JP, 'row[point=0; row=STACK_s0; minus=A0]', 'mean_diff,ci_lo,ci_hi', '%+.4f')
V('nStackEnergyMid', JP, 'row[point=2; row=STACK_s0; minus=A0] . mean_diff', '%.3f')
V('nStackEnergyLong', JP, 'row[point=8; row=STACK_s0; minus=A0] . mean_diff', '%.3f')
CI('nEgbFixedEnergyShort', JP, 'row[point=0; row=EGB-F_s0; minus=A0]', 'mean_diff,ci_lo,ci_hi', '%+.3f', hp=(DEC, 'key M5_EGB-F.seeds.EGB-F_s0.W4_joint.+0.es_minus_teacher'), note='also egbf_es.csv 0/EGB-F_s0/A0')
CI('nEgbFixedFellLong', PD, 'row[point=8; subset=all; target=fell; a=EGB-F_s0; b=CLIMRANK]', D3, '%.3f')
CI('nGvidBrierShort', 'T2/scores/decision_m3.json', 'key G3_p0_all', 'mean,lo,hi', '%+.3f', note='GVID - plain video (seeds 0-1), +0 all pins; no tables/*.csv holds the paired difference')
CI('nGvidSurvBrierLong', 'T2/scores/decision_m3.json', 'key G1_p8_survivors', 'mean,lo,hi', '%.3f', note='GVID - plain video, +8 survivors; no tables/*.csv holds the paired difference')
V('nVariantsCmr', 'logs/method_variants.jsonl', 'count lines[method=M1 CMR]', '%d')
V('nVariantsTsel', 'logs/method_variants.jsonl', 'count lines[method=M2 TSEL]', '%d')
V('nVariantsStack', 'logs/method_variants.jsonl', 'count lines[method=M4 STACK]', '%,d')

# ---------------------------------------------------------------- cube_stacks
CR, CV, CVF = T + 'cube_readout_real.csv', T + 'cube_video.csv', T + 'cube_video_s0-3.csv'
QS, QR = 'row[quantity=moved_call_rate; point=8; split=survivors]', 'row[quantity=recall_really_moved; point=0; split=all]'
V('nCubeRealRecall', CR, QR + ' . mean', '%.3f', note='also cube_video.csv real_readout')
V('nCubeVideoSurvCallLong', CV, QS + ' . video', '%.3f')
V('nCubeRealSurvCallLong', CV, QS + ' . real_readout', '%.3f', note='also cube_readout_real.csv')
CI('nCubeSurvExcessLong', CV, QS, 'diff_video_minus_real,lo,hi', '%+.3f')
CI('nCubeSurvExcessLongFourSeeds', CVF, QS, 'diff_video_minus_real,lo,hi', '%+.3f')
V('nCubeVideoRecallShort', CV, QR + ' . video', '%.3f')
CI('nCubeRecallGapShort', CV, QR, 'diff_video_minus_real,lo,hi', '%+.3f')
V('nCubeVideoRecallShortFourSeeds', CVF, QR + ' . video', '%.3f')
CI('nCubeRecallGapShortFourSeeds', CVF, QR, 'diff_video_minus_real,lo,hi', '%+.3f')

# ---------------------------------------------------------------- analysis: sensitivity, mechanism, EGB
FL = T + 'frames_left_by_split.csv'
V('nAzeroPredLateSurv', FL, 'row[point=8; split=survivors; class=6+; row=A0] . pred_moved', '%.3f', note='also robust_frames_left_survivors.csv')
V('nLearnedPredLateSurv', FL, 'row[point=8; split=survivors; class=6+; row=STEPB2M] . pred_moved', '%.3f')
V('nRealRateLateSurv', FL, 'row[point=8; split=survivors; class=6+; row=A0] . real_moved', '%.3f')
V('nSurvRealMovedMidPct', RBP, 'row[point=2; subset=undecided; row=FROZEN] . real_moved_rate', '%.0f', tf='x100')
V('nSurvRealMovedMid', RBP, 'row[point=2; subset=undecided; row=FROZEN] . real_moved_rate', '%.3f')
CI('nSurvMovedFrozenMinusAzeroMid', PD, 'row[point=2; subset=undecided; target=moved; a=FROZEN; b=A0]', D3, '%+.3f')
SE = T + 'sensitivity_outcome_p8.csv'
V('nSensDispLow', SE, 'distinct(disp_cm)[0]', '%d', note='sensitivity_outcome_p2.csv has the same grid')
V('nSensDispMid', SE, 'distinct(disp_cm)[1]', '%d')
V('nSensDispHigh', SE, 'distinct(disp_cm)[2]', '%d')
V('nSensTiltLow', SE, 'distinct(tilt_deg)[0]', '%d')
V('nSensTiltMid', SE, 'distinct(tilt_deg)[1]', '%d')
V('nSensTiltHigh', SE, 'distinct(tilt_deg)[2]', '%d')
V('nOverFixed', OP, 'row[row=A0FIX] . mean_overprediction', '%.3f')
CI('nOverFixedMinusAzero', OP, 'row[row=A0FIX]', 'paired_minus_A0,ci_lo_paired,ci_hi_paired', '%.3f', hp=(DEC, 'key C_A0FIX.paired'))
V('nFixedMoversDiff', PD, 'row[point=8; subset=visible; target=moved; a=A0FIX; b=A0] . mean_a_minus_b', '%+.3f', note="subset 'visible' = movers; also logs/decisions.json C_A0FIX.movers_brier_minus_A0")
V('nOverMoreParticles', OP, 'row[row=A0N4000] . mean_overprediction', '%.3f')
CI('nOverMoreParticlesMinusAzero', OP, 'row[row=A0N4000]', 'paired_minus_A0,ci_lo_paired,ci_hi_paired', '%+.3f', hp=(DEC, 'key C_A0N4000.paired'))
V('nCollapseShareShort', 'logs/g0a.json', 'key p0.undecided.A0_share_p01', '%.3f', note='tables/g0a.csv holds only the +8 value')
V('nCollapseShareLong', T + 'g0a.csv', 'row[check=A0 share p in {0,1}, +8 survivors] . value', '%.3f', note='also logs/g0a.json p8.undecided.A0_share_p01')
CI('nCmrTeacherEnergyLong', JP, 'row[point=8; row=CMR-T_s0; minus=A0]', 'mean_diff,ci_lo,ci_hi', '%.3f')
V('nTeacherEnergyShort', JS, 'row[point=0; row=A0] . energy_score', '%.3f', note='also main_table.csv A0 point 0 energy_score')
V('nShuffleEnergyChangeMax', T + 'es_dependence.csv', 'max rows[row=A0] . diff_shuffled_minus_control', '%.3f', note='largest of the three looks (first block of the file)')
FC = 'report/failure_cases.json'
V('nFailTeacherRecordings', FC, 'key selected.1.n_candidates', '%d')
V('nFailLearnedRecordings', FC, 'key selected.2.n_candidates', '%d')
V('nFailVideoRecordings', FC, 'key selected.3.n_candidates', '%d')
V('nFailControlRecordings', FC, 'key selected.5.n_candidates', '%d')

# Macros whose value differs from the number that was typed in the text before conversion (the source value is used).
# Named here without values; --check prints old and new and fails on any difference that is not named here.
INTENTIONAL = {
}

# ---------------------------------------------------------------- evaluation
_cache = {}


def _csv(path):
    if path not in _cache:
        rows = [r for r in csv.reader(open(OO + '/' + path)) if r and not r[0].startswith('#')]
        hdr = [h.strip() for h in rows[0]]
        k = len(hdr)
        rows = [[','.join(r[:len(r) - k + 1])] + r[len(r) - k + 1:] if len(r) > k else r for r in rows[1:]]
        _cache[path] = [dict(zip(hdr, [c.strip() for c in r])) for r in rows if len(r) == k]
    return _cache[path]


def _where(s):
    out = []
    for part in s.split(';'):
        if part.strip():
            k, v = part.split('=', 1)
            out.append((k.strip(), v.strip()))
    return out


def _num(x):
    if isinstance(x, bool):
        raise ValueError('boolean where a number is expected')
    if isinstance(x, (int, float)):
        return Decimal(repr(x))
    return Decimal(str(x).strip())


def _json_path(o, path):
    keys = path.split('.')
    cur = [o]
    for k in keys:
        nxt = []
        for c in cur:
            if k == '*':
                nxt += list(c.values()) if isinstance(c, dict) else list(c)
            elif isinstance(c, list):
                nxt.append(c[int(k)])
            else:
                nxt.append(c[k])
        cur = nxt
    return cur


def _cell(src, sel):
    """Value (Decimal) at (src, sel)."""
    path = OO + '/' + src
    m = re.match(r'^row\[(.*?)\] \. (\w+)(?: ~ (.+))?$', sel)
    if m:
        rows = [r for r in _csv(src) if all(r.get(k) == v for k, v in _where(m.group(1)))]
        assert len(rows) == 1, '%s %s: %d rows match' % (src, sel, len(rows))
        c = rows[0][m.group(2)]
        if m.group(3):
            g = re.search(m.group(3), c)
            assert g, '%s %s: no regex match in cell %r' % (src, sel, c)
            c = g.group(1)
        return _num(c)
    m = re.match(r'^count rows\[(.*?)\]$', sel)
    if m:
        return Decimal(sum(1 for r in _csv(src) if all(r.get(k) == v for k, v in _where(m.group(1)))))
    m = re.match(r'^distinct\((\w+)\)\[(\d+)\]$', sel)
    if m:
        return sorted(set(_num(r[m.group(1)]) for r in _csv(src)))[int(m.group(2))]
    m = re.match(r'^max rows\[(.*?)\] \. (\w+)$', sel)
    if m:
        vals = [_num(r[m.group(2)]) for r in _csv(src) if all(r.get(k) == v for k, v in _where(m.group(1)))]
        assert vals, '%s %s: no rows' % (src, sel)
        return max(vals)
    m = re.match(r'^(mean )?key (.+)$', sel)
    if m:
        vals = _json_path(json.load(open(path)), m.group(2))
        if m.group(1):
            return sum(_num(v) for v in vals) / Decimal(len(vals))
        assert len(vals) == 1, '%s %s: %d values' % (src, sel, len(vals))
        return _num(vals[0])
    m = re.match(r'^count lines\[(.*?)\]$', sel)
    if m:
        files = sorted(glob.glob(path))
        assert files, 'no file matches ' + src
        w = _where(m.group(1))
        return Decimal(sum(1 for f in files for l in open(f) if l.strip() and all(str(json.loads(l).get(k)) == v for k, v in w)))
    m = re.match(r'^line\[(.*?)\] \. (\w+)$', sel)
    if m:
        w = _where(m.group(1))
        ls = [d for d in (json.loads(l) for l in open(path) if l.strip()) if all(str(d.get(k)) == v for k, v in w)]
        assert len(ls) == 1, '%s %s: %d lines match' % (src, sel, len(ls))
        return _num(ls[0][m.group(2)])
    if sel == 'count lines':
        return Decimal(sum(1 for l in open(path) if l.strip()))
    m = re.match(r'^regex (.+)$', sel)
    if m:
        found = re.findall(m.group(1), open(path).read())
        assert found and len(set(found)) == 1, '%s %s: matches %r' % (src, sel, found[:5])
        return _num(found[0])
    raise ValueError('unknown selector: ' + sel)


def _fmt(v, fmt):
    """(text, halfway). Decimal v printed with fmt; minus -> \\m."""
    m = re.match(r'^%(\+?)(,?)(?:\.(\d+))?([df])$', fmt)
    assert m, 'bad format ' + fmt
    q = Decimal(1).scaleb(-int(m.group(3) or 0))
    r = v.quantize(q, rounding=ROUND_HALF_EVEN)
    half = (abs(v) / q) % 1 == Decimal('0.5')          # the cell sits exactly on a rounding half
    if m.group(4) == 'd' and not m.group(3):
        assert v == v.to_integral_value(), 'format %s on a non-integer %s' % (fmt, v)
    s = ('{:,f}' if m.group(2) else '{:f}').format(abs(r))
    sign = '\\m' if r.is_signed() else ('+' if m.group(1) else '')
    return sign + s, half


def evaluate(e):
    """-> dict(value=text, raw=str, flag=str)."""
    if 'parts' in e:
        a, b = (_cell(*p) for p in e['parts'])
        v = {'sum': a + b, 'diff': a - b, 'ratio': a / b, 'ratio_x100': a / b * 100}[e['tf']]
        text, half = _fmt(v, e['fmt'])
        return dict(value=text, raw='%s ; %s' % (a, b), flag='HALFWAY' if half else '')
    v = _cell(e['src'], e['sel'])
    if e['tf'] == 'x100':
        v = v * 100
    else:
        assert e['tf'] == '', 'unknown transform ' + e['tf']
    text, half = _fmt(v, e['fmt'])
    flag = ''
    h = None
    if e['hp']:                                           # the twin must be the same quantity: it must round to the cell
        h = _cell(*e['hp'])
        if e['tf'] == 'x100':
            h = h * 100
        step = Decimal(1).scaleb(v.as_tuple().exponent)
        assert abs(h - v) <= step / 2, 'higher-precision twin %s disagrees with the cell %s' % (h, v)
    if half:
        if h is not None:
            t2, half2 = _fmt(h, e['fmt'])
            flag = 'HALFWAY resolved by %s [%s] = %s (primary cell %s)' % (e['hp'][0], e['hp'][1], h, v)
            text = t2
        else:
            flag = 'HALFWAY unresolved (cell %s sits on a rounding half; half-even used)' % v
    return dict(value=text, raw=str(v), flag=flag)


def build():
    names = [e['name'] for e in REG]
    assert len(names) == len(set(names)), 'duplicate macro names: %s' % sorted(set(n for n in names if names.count(n) > 1))
    for n in names:
        assert re.match(r'^n[A-Z][A-Za-z]*$', n), 'bad macro name ' + n
    out = {}
    for e in REG:
        try:
            out[e['name']] = evaluate(e)
        except Exception as ex:
            raise SystemExit('FAILED %s (%s | %s): %r' % (e['name'], e['src'], e['sel'], ex))
    return out


def numbers_tex(vals):
    head = '% Generated by code/v1_numbers.py from the project result files. Do not edit; rerun the script.\n'
    return head + ''.join('\\newcommand{\\%s}{%s}\n' % (e['name'], vals[e['name']]['value']) for e in REG)


def write(vals):
    open(NUMBERS, 'w').write(numbers_tex(vals))
    with open(PROV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['macro', 'value', 'source_file', 'selector', 'format', 'transform', 'source_cell', 'flag', 'note'])
        for e in REG:
            v = vals[e['name']]
            w.writerow(['\\' + e['name'], v['value'], e['src'], e['sel'], e['fmt'], e['tf'], v['raw'], v['flag'], e['note']])


# ---------------------------------------------------------------- body scan
NUM = re.compile(r'\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?')
MACRO = re.compile(r'\\(n[A-Z][A-Za-z]*)(\{\})?(?![A-Za-z])')

# ALLOWED-STRUCTURAL: pattern rules only, for the categories the project owner listed. (category, regex); a literal is
# allowed when it lies inside a match of the regex on its line.
ALLOWED = [
    ('reference/label/citation key', r'\\(?:cite|ref|label|input|bibliography|bibliographystyle)\{[^}]*\}'),
    ('reference/label/citation key', r'\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}'),
    ('reference to another paper\'s appendix', r'App\.~B\.4, C\.1'),
    ('LaTeX layout number', r'p\{[0-9.]+\\textwidth\}'),
    ('look-length label', r'(?<![0-9.])\+[028](?![0-9.,]*[0-9])'),
    ('look-length label', r'\+0/\+2'),
    ('look-length label (definition of the offsets)', r'j \\in \\\{0, 2, 8\\\}'),
    ('look-length label (figure caption)', r'\$t_\\mathrm\{turn\}\$\+0, \+2 or \+8'),
    ('method/row/rule name with a digit', r'(?<![A-Za-z0-9])(?:A0|STEPB2M|M1--M6|W[123]|VACE-1\.3B|VACE-14B|1\.3B|14B|Wan2\.1-VACE|Wan~2\.2|World-P\$\^3\$|Gate 0)(?![A-Za-z0-9])'),
    ('index notation "k = 1" (on the owner\'s allowed list)', r'\$k = 1, \\dots, K_r\$'),
    ('figure panel label', r'\(b[12]\)'),
    ('enumeration marker', r'(?:^|(?<=\s))\([1-9]\)(?= [A-Z])'),
]

# UNSOURCED: explicit table. (regex that must contain the literal on its line, reason). Nothing is unsourced by default.
EXT = 'fact quoted from another paper; no project file holds it'
MATH = 'mathematical notation of the proposition (indicator value, exponent, probability 0 or 1), not a measured value'
SEED = 'seed index (a run label); the result files carry it inside row names (VIDEO-1.3B_s0-1, EGB-T_s0) or as side metadata (decision_m3.json seeds, the comment line of video14b.csv), not as a cell of the rows these sentences use'
FOLD = 'fold index (a label); folds are directories jobs/run_lora/f0..f4, no cell holds the range'
TERM = 'technical term, not a measured value (not on the allowed list, so listed here)'
UNSOURCED = [
    (r'(?<![A-Za-z0-9])3D(?![A-Za-z0-9])', TERM),
    (r'6-DoF', TERM),
    (r'rank-32 LoRA that gains', EXT + ' (RigidBench)'),
    (r'loses all 56 stable stacks', EXT + ' (PhySpark, verbatim quotation)'),
    (r'CC BY-NC 4\.0', 'licence version, part of the licence name; no project result file holds it'),
    (r'10,000 bootstrap resamples', 'code/score.py takes the paired-difference bootstrap from H.boot in v3/harness.py under deps/, outside OO; other scripts in code/ (robust.py, rank_reversal.py, rank_14b.py, ovf_score.py, fig1.py) set 10000 for their own bootstraps, not for the computation this sentence describes'),
    (r'Y_k \\in \\\{0, 1\\\}', MATH),
    (r'\\mathbf\{1\}\[Y_k = [01]\]', MATH),
    (r'\(1 - p_k\)\^2', MATH),
    (r'p_k\^2', MATH),
    (r'p_k = [01]\$', MATH),
    (r'\(1 - \\pi_k\)', MATH),
    (r'\\pi_k\)\^2', MATH),
    (r'seeds 0--[123]', SEED),
    (r'sampling seed 0', SEED),
    (r'on seed 0', SEED),
    (r'folds 1--4', FOLD),
    (r'the last \$\\leq\$ 21 model frames', 'context length KEEP is defined in e3_vace_continue.py under deps/, outside OO (code/train_lora.py only names it in a docstring)'),
    (r'16 fps, a fixed prompt', 'model frame rate FPS_MODEL is defined in e3_vace_continue.py under deps/, outside OO'),
    (r'80 TEST recordings', 'the TEST split is sealed (OO/TEST must not be opened); no file in tables/ and no constant in code/*.py (searched for 80 next to test/seal) holds its size'),
    (r'with 6 or more frames left', "bin edge; it exists only inside the class label '6+' of frames_left_by_split.csv"),
    (r'to 16 or 20 fps', 'variant settings; they exist only inside the row names A0FPS16 / A0FPS20 (code/t1_units.py tags fps16, fps20)'),
    (r'\$p\$ exactly 0 or 1', 'definition of the collapse share (probability exactly 0 or 1), not a measured value'),
    (r'\$p\$ = 1\.0, every surviving', 'failure_cases.json stores the loss of the median case (a Brier sum), not this probability; no cell holds it'),
    (r'logit coefficient \\m[0-9.]+ for EGB-T, \+[0-9.]+ for EGB-L', 'candidate source T2/egb/frozen_coefs.json, coefs.A0|p8|moved|survivor.w.1 and coefs.STEPB2M|p8|moved|survivor.w.1 (-0.1013, +0.2603); left as literals because the sentence does not say moved or fell, nor whether the all-dev fit or the cross-fitted fits are meant'),
    (r'assumed \(30 fps\)', 'assumed dataset frame rate; no result file in OO holds it'),
]


def body_range(lines):
    a = next(i for i, l in enumerate(lines) if l.startswith('\\begin{abstract}'))
    b = next(i for i, l in enumerate(lines) if l.strip() == '\\clearpage' and lines[i + 1].strip() == '\\onecolumn')
    return a, b


def classify(line, m):
    for cat, rx in ALLOWED:
        for g in re.finditer(rx, line):
            if g.start() <= m.start() and m.end() <= g.end():
                return 'ALLOWED-STRUCTURAL', cat
    for rx, why in UNSOURCED:
        for g in re.finditer(rx, line):
            if g.start() <= m.start() and m.end() <= g.end():
                return 'UNSOURCED', why
    return 'UNCLASSIFIED', ''


def scan(lines):
    a, b = body_range(lines)
    out = []
    for i in range(a, b):
        for m in NUM.finditer(lines[i]):
            kind, why = classify(lines[i], m)
            out.append((i + 1, m.group(), lines[i][max(0, m.start() - 20):m.end() + 20], kind, why))
    return out


# ---------------------------------------------------------------- check
def roundtrip(vals):
    """Expand the macros of main.tex and compare with the backup, line by line. -> (ok, differences, n_macro_uses)."""
    new = open(MAIN).read().split('\n')
    old = open(BACKUP).read().split('\n')
    inp = [i for i, l in enumerate(new) if l.strip() == '\\input{numbers.tex}']
    if len(inp) != 1:
        print('FAIL: main.tex must hold exactly one \\input{numbers.tex} line (found %d)' % len(inp))
        return False, [], 0
    new = new[:inp[0]] + new[inp[0] + 1:]
    if len(new) != len(old):
        print('FAIL: main.tex has %d lines without the \\input line, the backup has %d' % (len(new), len(old)))
        return False, [], 0
    ok, diffs, uses = True, [], 0
    for k, (n, o) in enumerate(zip(new, old)):
        i = k + (k >= inp[0])                            # line number in main.tex (0-based)
        parts, names, pos = [], [], 0
        for m in MACRO.finditer(n):
            if m.group(1) not in vals:
                continue
            parts.append(re.escape(n[pos:m.start()]))
            names.append(m.group(1))
            pos = m.end()
        if not names:
            if n != o:
                ok = False
                print('FAIL line %d: text changed outside any macro' % (i + 1))
            continue
        parts.append(re.escape(n[pos:]))
        g = re.fullmatch(r'((?:\\m|\+)?\d[\d,]*(?:\.\d+)?)'.join(parts), o)
        if not g:
            ok = False
            print('FAIL line %d: text changed outside the macros (the backup line does not match the macro skeleton)' % (i + 1))
            continue
        uses += len(names)
        for name, was in zip(names, g.groups()):
            if was != vals[name]['value']:
                diffs.append((i + 1, name, was, vals[name]['value']))
    return ok, diffs, uses


def abstract_words(vals):
    t = open(MAIN).read()
    a = t[t.index('\\begin{abstract}') + len('\\begin{abstract}'):t.index('\\end{abstract}')]
    a = MACRO.sub(lambda m: vals[m.group(1)]['value'] if m.group(1) in vals else m.group(0), a)
    a = a.replace('\\m', '-').replace("``", '').replace("''", '')
    return len(a.split())


def check(vals):
    bad = False
    src = {e['name']: e for e in REG}
    print('== (a) round trip: main.tex with macros expanded vs logs/v1_main_before_numbers.tex')
    ok, diffs, uses = roundtrip(vals)
    bad |= not ok
    used = set(m for m, _ in MACRO.findall(open(MAIN).read()) if m in vals)
    print('macro uses in main.tex: %d (%d distinct of %d registered)' % (uses, len(used), len(REG)))
    unused = [e['name'] for e in REG if e['name'] not in used]
    if unused:
        print('note: registered but not used in main.tex: ' + ', '.join(unused))
    for line, name, was, now in diffs:
        tag = 'INTENTIONAL' if name in INTENTIONAL else 'FAIL (not named in INTENTIONAL)'
        bad |= name not in INTENTIONAL
        print('%s MISMATCH line %d: text had %s, source gives %s  [\\%s <- %s | %s]%s' % (
            tag, line, was, now, name, src[name]['src'], src[name]['sel'], '  (' + INTENTIONAL[name] + ')' if name in INTENTIONAL else ''))
    stale = [k for k in INTENTIONAL if k not in set(d[1] for d in diffs)]
    if stale:
        bad = True
        print('FAIL: named in INTENTIONAL but no difference found: ' + ', '.join(stale))
    if ok and not diffs:
        print('identical after expansion (apart from the \\input{numbers.tex} line)')
    half = [(e['name'], vals[e['name']]) for e in REG if vals[e['name']]['flag']]
    print('half-way rounding cases: %d' % len(half))
    for n, v in half:
        print('  \\%s = %s: %s' % (n, v['value'], v['flag']))

    print('== (b) numeric literals left in the body (abstract .. \\clearpage\\onecolumn)')
    lines = open(MAIN).read().split('\n')
    rows = scan(lines)
    cnt = {}
    for line, lit, ctx, kind, why in rows:
        cnt[kind] = cnt.get(kind, 0) + 1
        print('%-18s line %3d  %-7s ...%s...  %s' % (kind, line, lit, ctx, '[' + why + ']'))
    cats = {}
    for line, lit, ctx, kind, why in rows:
        if kind == 'ALLOWED-STRUCTURAL':
            cats[why] = cats.get(why, 0) + 1
    print('totals: ' + ', '.join('%s %d' % kv for kv in sorted(cnt.items())))
    print('allowed-structural by category: ' + '; '.join('%s %d' % kv for kv in sorted(cats.items())))
    if cnt.get('UNCLASSIFIED'):
        bad = True
        print('FAIL: %d unclassified literal(s)' % cnt['UNCLASSIFIED'])

    print('== (c) housekeeping')
    if not os.path.exists(NUMBERS) or open(NUMBERS).read() != numbers_tex(vals):
        bad = True
        print('FAIL: report/v1/numbers.tex is missing or stale; run code/v1_numbers.py')
    else:
        print('numbers.tex is current (%d macros)' % len(REG))
    nw = abstract_words(vals)
    print('abstract: %d words after macro expansion (limit 200)' % nw)
    bad |= nw > 200
    print('CHECK ' + ('FAILED' if bad else 'PASSED'))
    return 1 if bad else 0


if __name__ == '__main__':
    vals = build()
    if '--check' in sys.argv:
        sys.exit(check(vals))
    write(vals)
    half = [e['name'] for e in REG if vals[e['name']]['flag']]
    print('wrote %s (%d macros) and %s; half-way cases: %d' % (NUMBERS, len(REG), PROV, len(half)))
