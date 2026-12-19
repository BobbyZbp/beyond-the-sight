"""Card BL2 (builder): stage the units of the BL2 base3 rows (COSMOS2B, LTXV) with base3_units.py's own staging code, unchanged, but
with the row's seeds (seed 0 only, card BL2) and the two new modules. base3_units.py itself is not edited.
    python base3_units_bl2.py --row COSMOS2B|LTXV [--root DIR] [--out DIR] [--only-idx 0,1,2,4] [--check]
Units: 126 dev recordings x points (+0, +2) x seed 0 = 252 per row; tiers as base3_lib (tier4 / tier2 / tier1 = 64 / 62 / 126).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base3_units as U  # noqa: E402

ROWS = {'COSMOS2B': 'base3_cosmos2b', 'LTXV': 'base3_ltxv'}

if __name__ == '__main__':
    row = sys.argv[sys.argv.index('--row') + 1]
    U.MODULES = dict(ROWS)
    U.SEEDS = tuple(__import__(ROWS[row]).SEEDS)
    assert U.SEEDS == (0,), U.SEEDS
    U.main()
