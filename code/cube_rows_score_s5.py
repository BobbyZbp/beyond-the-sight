"""S5 (commander, 2026-12-12): BASE_CUBE at +2 for code/cube_rows_score.py, without editing that file.
The +2 BASE_CUBE clips were made today by the debug jobs bts-cube2a / bts-cube2b from the CB1 staging folder
jobs/run_cube_cb1/base (CB1_report item 5 (a) and CB2 item 7): clips/p2/<scene>/seed0/readout_frame.png, VACE-1.3B, cube prompt A2,
seed 0; meta.json equals the Dec-10 +0 clip settings except the point-dependent fields (point, gap, look_end, frames used).
This wrapper only (1) points SRC['BASE_CUBE'] at that folder for point 2 (points 0 / 8 keep jobs/run_cube) and
(2) adds 2 to POINTS['BASE_CUBE']; reading, scoring, intervals and output paths are cube_rows_score.py's own.

    PYTHONPATH= python code/cube_rows_score_s5.py read --row BASE_CUBE --point 2
    PYTHONPATH= python code/cube_rows_score_s5.py score           -> tables/cube_rows_score.csv (as cube_rows_score.py score)
"""
import sys

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cube_rows_score as CRS  # noqa: E402

_old = CRS.SRC['BASE_CUBE']


def _base(p, s):
    if p == 2:
        return '%s/jobs/run_cube_cb1/base/clips/p2/%s/seed0/readout_frame.png' % (CRS.L.OO, s.replace('/', '__'))
    return _old(p, s)


CRS.SRC['BASE_CUBE'] = _base
CRS.POINTS['BASE_CUBE'] = (0, 2, 8)

# ------------------------------------------------------------------ S6 (decision C62, verifier V27): two additions, appended only
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

TAB = CRS.L.OO + '/tables/cube_rows_score.csv'
NEWCOLS = ['real_n_rec_same', 'real_H_same_recs', 'real_F_same_recs', 'real_dprime_same_recs', 'diff', 'diff_lo', 'diff_hi']


def _mats(reads, p, subset, ver):
    """per-recording [hits, n_moved, fa, n_stayed] per video row, same object set and scoring as cube_rows_score.cmd_score"""
    P = CRS.L.pins(p); real = reads[('REAL', p)]
    objs = [r for r in P if (subset == 'all' or r['split'] == 'undecided') and real[r['scene']][str(r['object'])][ver] is not None]
    out = {}
    for rw in ('REAL', 'BASE_CUBE', 'FROZEN_VIDEO_CUBE', 'TIER0_GT_CUBE'):
        C = reads[(rw, p)]; M = {}
        for r in objs:
            s, k = r['scene'], str(r['object'])
            if s not in C:
                continue
            rc = real[s][k][ver]; c = C[s][k][ver]
            if c is None:
                continue
            m = M.setdefault(s, [0, 0, 0, 0])
            if r['outcome'] > 0:
                m[1] += 1
                m[0] += int(c != 'STAYED') if (rw == 'REAL' or ver == 'v2') else int(c == 'MOVED' or (c == 'GONE_ALTERED' and rc == 'GONE_ALTERED'))
            else:
                m[3] += 1; m[2] += int(c != 'STAYED')
        out[rw] = M
    return out, sorted({r['scene'] for r in objs})


def augment():
    """(i) beside every row, REAL on the SAME recordings as that row (differs from real_H / real_F only for TIER0_GT_CUBE at +2 / +8);
    (ii) appended rows: TIER0_GT_CUBE - REAL (H3, F3, d') paired on the render's recordings (bootstrap 10,000, default_rng(0) over
    those recordings), and BASE_CUBE - FROZEN_VIDEO_CUBE d' (same index matrix as the table's R-C3 (a) rows). Existing cells unchanged."""
    reads = {}
    for row, pts in CRS.POINTS.items():
        for p in pts:
            f = CRS.RD / ('%s_p%d.json' % (row, p))
            if f.exists():
                reads[(row, p)] = json.load(open(f))['calls']
    rows = list(csv.DictReader(open(TAB)))
    old_cols = list(rows[0].keys())
    add, checks = [], 0
    for p in (0, 2, 8):
        for subset in ('all', 'undecided'):
            for ver in ('v4', 'v2'):
                per, recs = _mats(reads, p, subset, ver)
                full_idx = CRS._boot_idx(len(recs))
                res = {}
                for rw, M in per.items():
                    res[rw] = CRS._rates(np.array([M.get(s, [0, 0, 0, 0]) for s in recs], float), full_idx)
                # self-check: reproduce the table's own point estimates and intervals
                for r in rows:
                    if r['comparison'] == '' and int(r['point']) == p and r['subset'] == subset and r['readout'] == ver and r['row'] in res:
                        pe, H, F, d = res[r['row']]
                        assert abs(pe[0] - float(r['H3'])) < 6e-5 and abs(pe[1] - float(r['F3'])) < 6e-5, r
                        assert abs(CRS.q(H)[0] - float(r['H3_lo'])) < 6e-5 and abs(CRS.q(d)[1] - float(r['d_hi'])) < 6e-4, r
                        checks += 1
                        own = sorted(per[r['row']])
                        Mr = np.array([per['REAL'][s] for s in own], float)
                        pr = CRS._rates(Mr, CRS._boot_idx(len(own)))[0]
                        r.update(real_n_rec_same=len(own), real_H_same_recs=round(pr[0], 4), real_F_same_recs=round(pr[1], 4),
                                 real_dprime_same_recs=round(pr[2], 3))
                # (ii a) render - real, paired on the render's recordings
                own = sorted(per['TIER0_GT_CUBE']); idx = CRS._boot_idx(len(own))
                Mt = np.array([per['TIER0_GT_CUBE'][s] for s in own], float); Mr = np.array([per['REAL'][s] for s in own], float)
                (pt, Ht, Ft, dt), (pr, Hr, Fr, dr) = CRS._rates(Mt, idx), CRS._rates(Mr, idx)
                tt = Mt.sum(0); lown = tt[1] < 20 or tt[3] < 20 or len(own) < 10
                for nm, x, e in (('H3', pt[0] - pr[0], Ht - Hr), ('F3', pt[1] - pr[1], Ft - Fr), ("d'", pt[2] - pr[2], dt - dr)):
                    lo, hi = CRS.q(e)
                    add.append(dict(row='TIER0_GT_CUBE - REAL', point=p, subset=subset, readout=ver, n_rec=len(own), n_moved=int(tt[1]),
                                    n_stayed=int(tt[3]), comparison='render - real on the same %d recordings (paired): %s difference %+.4f [%+.4f, %+.4f]'
                                    % (len(own), nm, x, lo, hi), verdict='low n' if lown else 'descriptive',
                                    diff=round(x, 4), diff_lo=round(lo, 4), diff_hi=round(hi, 4)))
                # (ii b) BASE - FROZEN_VIDEO d' (both rows have every recording; the table's index matrix)
                if ('BASE_CUBE', p) in reads and set(per['BASE_CUBE']) == set(recs) and set(per['FROZEN_VIDEO_CUBE']) == set(recs):
                    (pa, Ha, Fa, da), (pb, Hb, Fb, db) = res['BASE_CUBE'], res['FROZEN_VIDEO_CUBE']
                    for r in rows:   # self-check against the table's R-C3 (a) H3 row
                        if r['row'] == 'BASE_CUBE - FROZEN_VIDEO_CUBE' and int(r['point']) == p and r['subset'] == subset and r['readout'] == ver \
                                and 'H3 difference' in r['comparison']:
                            assert ('%+.4f [%+.4f, %+.4f]' % (pa[0] - pb[0], *CRS.q(Ha - Hb))) in r['comparison'], r; checks += 1
                    tb = np.array([per['BASE_CUBE'][s] for s in recs], float).sum(0)
                    lown = min(tb[1], tb[3]) < 20 or len(recs) < 10
                    lo, hi = CRS.q(da - db)
                    add.append(dict(row='BASE_CUBE - FROZEN_VIDEO_CUBE', point=p, subset=subset, readout=ver, n_rec=len(recs), n_moved=int(tb[1]),
                                    n_stayed=int(tb[3]), comparison="R-C3 (a) BASE_CUBE - FROZEN_VIDEO_CUBE: d' difference %+.3f [%+.3f, %+.3f]"
                                    % (pa[2] - pb[2], lo, hi), verdict='low n' if lown else 'descriptive',
                                    diff=round(pa[2] - pb[2], 4), diff_lo=round(lo, 4), diff_hi=round(hi, 4)))
    cols = old_cols + NEWCOLS
    with open(TAB, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval=''); w.writeheader()
        [w.writerow(r) for r in rows]; [w.writerow(r) for r in add]
    print('S6: %d self-checks passed; %d rows kept, %d appended; sha256 %s' % (checks, len(rows), len(add),
                                                                              hashlib.sha256(open(TAB, 'rb').read()).hexdigest()))
    for r in add:
        if r['readout'] == 'v4':
            print('+%d %-6s %-30s %s [%s]' % (r['point'], r['subset'], r['row'], r['comparison'], r['verdict']))


if __name__ == '__main__':
    if sys.argv[1] == 'read':
        CRS.cmd_read(sys.argv[sys.argv.index('--row') + 1], int(sys.argv[sys.argv.index('--point') + 1]))
    elif sys.argv[1] == 'score':
        CRS.cmd_score('')
        print('cube_rows_score.py table sha256', hashlib.sha256(open(TAB, 'rb').read()).hexdigest())
        augment()
