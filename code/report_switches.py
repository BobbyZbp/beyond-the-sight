"""Build W16 (decisions C65b, C67, C67a; verifier V33): the report's switches, ONE line each. report_numbers.py writes them into
numbers.tex as LaTeX \\if switches; fig_hf_report.py and fig_r2_report.py read POSTFIX_EXTRA_VERIFIED too.

POSTFIX_EXTRA_VERIFIED  (\\ifPostfixExtraVerified): the post-fix cells that V33 did not check and C67a lists as "not yet verified":
    the rule-gate rows (R1/R2/R3 state, ablations, figures), the physics rows of the ablation table (no-gate d' difference,
    first future against the four, +8), the "fell" block at +2 and the +8 rows. False: the course version does not print them;
    the extended version prints them marked "not yet verified". Set True once a verifier's decision entry records them.
CUBE_STATE_RESULT       (\\ifCubeState): the second set-up's state-level result (cube stacks, C64). False: the 4-sentence
    paragraph prints nothing about results and the W14 cube VIDEO sentences stay. Set True only when the result is verified
    (and add its sentence then).
CUBE_SEALED             (\\ifCubeSealed): off = the text says the sealed cube part was not run.
TEST_HYP_DIR            (\\ifTestAvailable; its sibling inputs/ folder gives \\ifTestElig: DONE_eligibility.json and
    curve_excluded.json, the eligible count and the exclusions by reason): the sealed TEST run's hypotheses folder. report_numbers.py only tests whether
    TEST_hypotheses.csv, dev_vs_this.csv and verdict.txt exist there (and that verdict.txt has the three result lines); it never
    creates the folder. REPORT_TEST_HYP_DIR in the environment overrides it, for format tests on rehearsal files ONLY (never
    in build_reports.sh).
"""
import os

POSTFIX_EXTRA_VERIFIED = True   # build W17: V34 part 2 / C68 confirmed them (picture METHOD_K4 rows stay marked in the text)
CUBE_STATE_RESULT = True        # build W17: C68 (V34 part 1) verified the cube development result
CUBE_SEALED = False             # build W17: the sealed cube part (70 recordings) was not run; turn on only with its verified result
TEST_HYP_DIR = os.environ.get('REPORT_TEST_HYP_DIR', '/pscratch/sd/b/bobby/rfr_b/oov2/test_run/hypotheses')
