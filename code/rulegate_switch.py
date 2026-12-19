"""Card W10 (decision C58, verifier V25 flag 2): which rule-gate row the report prints.
The verified RULEGATE rows were computed on the corrected-pin filter (A0FIX); the method uses the plain filter (A0).
C58 orders a like-for-like row RULEGATE_A0. Once it is in tables/R1_which_objects_fall.csv, tables/R2_coverage.csv and
tables/ablations.csv and the decision log records it as verified, change the ONE line below to 'RULEGATE_A0'.
report_numbers.py, fig_hf_report.py and fig_r2_report.py read it; the label macro \\RuleGateNote follows it.
"""
RULEGATE_ROW = 'RULEGATE_A0'   # card W11: verified V24d, adopted C58b (tables R1 a4831768, R2 33ccb888, ablations f9d90609)

# text printed after "rule gate" in the report (macro \RuleGateNote) and in the figure labels
RULEGATE_NOTE = {'RULEGATE': ' (computed on the corrected-pin filter)', 'RULEGATE_A0': ''}[RULEGATE_ROW]
RULEGATE_FIG_NOTE = {'RULEGATE': 'corrected-pin filter', 'RULEGATE_A0': ''}[RULEGATE_ROW]
