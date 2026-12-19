"""CB2 item 3 (decision.md C41): the cube video and state rows, read with the FROZEN read-outs v4 (code/readout4.py) and v2
(code/readout2.py), both imported unchanged. All cube quantities are DESCRIPTIVE (C41 (b)); a "low n" cell carries that word instead.

Reference for every read = camera A's t_turn frame and DAM4SAM masks (cube/readout_real.json frames; bowling reread4 convention).
Rows and frames read:
  REAL               real camera-A t_return frame (taken from cube/cb1/instrument_objects.json, written by code/cb1_instrument.py
                     with the same read-outs and reference; re-read here with --row REAL as a check)
  BASE_CUBE          jobs/run_cube/clips/p{0,8}/<scene>/seed0/readout_frame.png (Dec-10 VACE-1.3B clips, cube prompt A2; seed 0)
  FROZEN_VIDEO_CUBE  jobs/run_cube_cb1/frozen_video/clips/p{0,2,8}/<scene>/readout_frame.png (code/cb1_frozen_cube.py)
  TIER0_GT_CUBE      cube/cb1/t0gt/p{0,2,8}/<scene>/render.png (code/cb1_t0_batch.py)
Object set per point = role-2 cubes of cube/pins_p{k}.json that the read-out can read on the REAL frame (same skip rules; 766 at
+0/+2, 692 at +8), identical for every row; a recording whose row frame is missing is left out of that row (n printed).
Scoring C26a (i): truly-stayed cube: false alarm iff the row's class is not STAYED (F3); truly-moved cube: hit iff MOVED, or
GONE_ALTERED while the REAL frame is GONE_ALTERED too (H3). v2 has two classes only (STAYED / not): its H3 = not-STAYED share.
For REAL itself H3 = not-STAYED share (C26a (i), real frames). d' = Phi^-1(H') - Phi^-1(F'), H' = (h+.5)/(n_m+1), F' likewise,
inside every resample. Intervals: bootstrap over recordings, 10,000, numpy default_rng(0), pooled ratios per resample (the same
index matrix for the rows compared, so the differences are paired). Subsets: all cubes; cubes not seen moving (split undecided).
State rows FROZEN, CLIM: p_frozen / p_clim of cube/pins_p{k}.json (code/cube_rows.py; the same files the physics scorer
code/cube_physics.py joins its forecasts to), called moved iff p >= .5, on the same cubes.
Comparisons: R-C3 (a) BASE_CUBE - FROZEN_VIDEO_CUBE (H3, F3); R-C3 (d) BASE_CUBE F3 - REAL F (limit +.03 printed for reference);
R-C6 G2 on indices 6, 16, ..., 96 of the sorted 108 kept: v4 agreement with truth (not-STAYED vs moved) on TIER0_GT_CUBE renders
and on the real frames, difference render - real with its sign, |diff| vs the .05 band.
low n: < 20 truly-stayed or < 20 truly-moved cubes, or < 10 recordings.

    PYTHONPATH= python code/cube_rows_score.py read --row ROW --point K     -> cube/cb2_reads/<ROW>_p<K>.json (refuses to overwrite)
    PYTHONPATH= python code/cube_rows_score.py score                        -> tables/cube_rows_score.csv, cube/cb2_reads/summary.json
--interim: TIER0_GT_CUBE from <ROW>_p<K>_interim.json (G2 sample only), outputs tables/cube_rows_score_interim.csv.
(tables/cube_rows.csv is the Dec-10 FROZEN/CLIM table of code/cube_rows.py and is NOT overwritten: this table has a new name.)
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cb1_lib as L  # noqa: E402

RD = Path(L.CU + '/cb2_reads')
SRC = {'BASE_CUBE': lambda p, s: '%s/jobs/run_cube/clips/p%d/%s/seed0/readout_frame.png' % (L.OO, p, s.replace('/', '__')),
       'FROZEN_VIDEO_CUBE': lambda p, s: '%s/jobs/run_cube_cb1/frozen_video/clips/p%d/%s/readout_frame.png' % (L.OO, p, s.replace('/', '__')),
       'TIER0_GT_CUBE': lambda p, s: '%s/cb1/t0gt/p%d/%s/render.png' % (L.CU, p, s.replace('/', '__')),
       'REAL': None}
POINTS = {'REAL': (0, 2, 8), 'BASE_CUBE': (0, 8), 'FROZEN_VIDEO_CUBE': (0, 2, 8), 'TIER0_GT_CUBE': (0, 2, 8)}
G2IDX = list(range(6, 97, 10))
NB = 10000


def cmd_read(row, point, tag=''):
    out = RD / ('%s_p%d%s.json' % (row, point, tag))
    if out.exists():
        raise SystemExit('refusing to overwrite %s' % out)
    g = L.install()
    sys.path.insert(0, L.E3R)
    from rfr.gen3c_bridge import scene_memory as sm
    from PIL import Image
    import readout4 as R4
    import readout2 as R2
    fr = L.readout_frames(); objs = {}
    for r in L.pins(point):
        objs.setdefault(r['scene'], []).append(int(r['object']))
    res, missing = {}, []
    for s in sorted(objs):
        f = fr[s]; seq = g.Seq(s)
        A = sm.Cam(seq, f['camera'], int(f['t_turn']))
        if row == 'REAL':
            F = sm.Cam(seq, f['camera'], int(f['t_return'])).rgb
        else:
            pth = SRC[row](point, s)
            if not os.path.exists(pth):
                missing.append(s); continue
            F = np.array(Image.open(pth))[..., :3]
            assert F.shape == (480, 640, 3), (pth, F.shape)
        ids = sorted(objs[s])
        o4, reg = R4.read4(F, A, ids); o2, _ = R2.read(F, A, ids)
        res[s] = {str(k): dict(v4=o4[k]['cls'] if k in o4 else None,
                               v2=(None if k not in o2 else ('STAYED' if o2[k]['stayed'] else 'NOT'))) for k in ids}
        res[s]['_shift4'] = reg['shift']
    RD.mkdir(parents=True, exist_ok=True)
    json.dump(dict(row=row, point=point, reference='camera A t_turn frame + masks (cube/readout_real.json)', readout4='code/readout4.py',
                   readout2='code/readout2.py', source=(SRC[row](point, '<scene>') if SRC[row] else 'real t_return frame'),
                   missing_recordings=missing, calls=res), open(out, 'w'), indent=0)
    print(row, point, 'recordings read', len(res), 'missing', len(missing))


def _boot_idx(nrec):
    return np.random.default_rng(0).integers(0, nrec, size=(NB, nrec))


def _rates(M, idx):
    """M: (R, 4) per-recording [hits, n_moved, fa, n_stayed]; returns point estimates and resampled H, F, d'."""
    S = M[idx].sum(1)
    H = S[:, 0] / np.maximum(S[:, 1], 1); F = S[:, 2] / np.maximum(S[:, 3], 1)
    d = norm.ppf((S[:, 0] + .5) / (S[:, 1] + 1)) - norm.ppf((S[:, 2] + .5) / (S[:, 3] + 1))
    t = M.sum(0)
    pe = (t[0] / max(t[1], 1), t[2] / max(t[3], 1), norm.ppf((t[0] + .5) / (t[1] + 1)) - norm.ppf((t[2] + .5) / (t[3] + 1)))
    return pe, H, F, d


def q(x):
    return float(np.quantile(x, .025)), float(np.quantile(x, .975))


def cmd_score(tag=''):
    reads = {}
    for row, pts in POINTS.items():
        for p in pts:
            f = RD / ('%s_p%d.json' % (row, p))
            if tag and row == 'TIER0_GT_CUBE':
                f = RD / ('%s_p%d%s.json' % (row, p, tag))
            if f.exists():
                reads[(row, p)] = json.load(open(f))['calls']
    kept = sorted(L.kept()); g2 = set(kept[i] for i in G2IDX)
    rows, summ = [], {}
    for p in (0, 2, 8):
        P = L.pins(p); real = reads[('REAL', p)]
        for subset in ('all', 'undecided'):
            sub = [r for r in P if subset == 'all' or r['split'] == 'undecided']
            for ver in ('v4', 'v2'):
                objs = [r for r in sub if real[r['scene']][str(r['object'])][ver] is not None]   # readable on the real frame
                cand = [('REAL', None)] + [(rw, None) for rw in ('BASE_CUBE', 'FROZEN_VIDEO_CUBE', 'TIER0_GT_CUBE') if (rw, p) in reads] \
                    + [('FROZEN', 'p_frozen'), ('CLIM', 'p_clim')]
                # common recordings: every row present (state rows always are); paired bootstrap on that list
                recs = sorted({r['scene'] for r in objs})
                per = {}
                for rw, pk in cand:
                    C = reads.get((rw, p))
                    M = {}
                    for r in objs:
                        s, k = r['scene'], str(r['object'])
                        if pk is None and s not in C:
                            continue
                        rc = real[s][k][ver]
                        if pk is not None:
                            c = 'NOT' if r[pk] >= 0.5 else 'STAYED'
                        else:
                            c = C[s][k][ver]
                            if c is None:
                                continue
                        m = M.setdefault(s, [0, 0, 0, 0])
                        if r['outcome'] > 0:
                            m[1] += 1
                            if rw == 'REAL' or ver == 'v2' or pk is not None:
                                m[0] += int(c != 'STAYED')
                            else:
                                m[0] += int(c == 'MOVED' or (c == 'GONE_ALTERED' and rc == 'GONE_ALTERED'))
                        else:
                            m[3] += 1; m[2] += int(c != 'STAYED')
                    per[rw] = M
                full = [rw for rw, _ in cand if set(per[rw]) == set(recs)]
                idx = _boot_idx(len(recs))
                mats = {rw: np.array([per[rw].get(s, [0, 0, 0, 0]) for s in recs], float) for rw in per}
                res = {rw: _rates(mats[rw], idx) for rw in per}
                rH, rF = res['REAL'][0][0], res['REAL'][0][1]
                for rw, _ in cand:
                    pe, H, F, d = res[rw]; t = mats[rw].sum(0); nrec = len(per[rw])
                    lown = t[1] < 20 or t[3] < 20 or nrec < 10
                    rows.append(dict(row=rw, point=p, subset=subset, readout=ver, n_rec=nrec, n_moved=int(t[1]), n_stayed=int(t[3]),
                                     H3=round(pe[0], 4), H3_lo=round(q(H)[0], 4), H3_hi=round(q(H)[1], 4),
                                     F3=round(pe[1], 4), F3_lo=round(q(F)[0], 4), F3_hi=round(q(F)[1], 4),
                                     dprime=round(pe[2], 3), d_lo=round(q(d)[0], 3), d_hi=round(q(d)[1], 3),
                                     real_H=round(rH, 4), real_F=round(rF, 4), diff_H3_minus_real=round(pe[0] - rH, 4),
                                     diff_F3_minus_real=round(pe[1] - rF, 4), all_recordings_present=rw in full,
                                     comparison='', verdict='low n' if lown else 'descriptive'))
                # R-C3 (a) BASE - FROZEN_VIDEO; R-C3 (d) BASE F3 - REAL F (paired, same resamples)
                def pdiff(a, b, label):
                    if a not in res or b not in res:
                        return
                    (pa, Ha, Fa, _), (pb, Hb, Fb, _) = res[a], res[b]
                    lown = min(mats[a].sum(0)[1], mats[a].sum(0)[3]) < 20 or len(recs) < 10
                    for nm, xa, xb, ea, eb in (('H3', pa[0], pb[0], Ha, Hb), ('F3', pa[1], pb[1], Fa, Fb)):
                        if label.startswith('R-C3 (d)') and nm == 'H3':
                            continue
                        lo, hi = q(ea - eb)
                        rows.append(dict(row='%s - %s' % (a, b), point=p, subset=subset, readout=ver, n_rec=len(per[a]),
                                         n_moved=int(mats[a].sum(0)[1]), n_stayed=int(mats[a].sum(0)[3]),
                                         comparison='%s: %s difference %+.4f [%+.4f, %+.4f]%s' % (label, nm, xa - xb, lo, hi,
                                                     ' (bowling limit +.03, reference only)' if label.startswith('R-C3 (d)') else ''),
                                         verdict='low n' if lown else 'descriptive'))
                pdiff('BASE_CUBE', 'FROZEN_VIDEO_CUBE', 'R-C3 (a) BASE_CUBE - FROZEN_VIDEO_CUBE')
                pdiff('BASE_CUBE', 'REAL', 'R-C3 (d) BASE_CUBE F3 - REAL F')
        # R-C6 G2 (v4, all cubes of the 10 G2 recordings)
        if ('TIER0_GT_CUBE', p) in reads:
            T = reads[('TIER0_GT_CUBE', p)]
            ag_r, ag_g, n = [], [], 0
            for r in P:
                s, k = r['scene'], str(r['object'])
                if s not in g2 or s not in T or real[s][k]['v4'] is None or T[s][k]['v4'] is None:
                    continue
                y = int(r['outcome'] > 0)
                ag_r.append(int(real[s][k]['v4'] != 'STAYED') == y); ag_g.append(int(T[s][k]['v4'] != 'STAYED') == y)
            if ag_r:
                dlt = float(np.mean(ag_g) - np.mean(ag_r))
                nrec = len({r['scene'] for r in P if r['scene'] in g2 and r['scene'] in T})
                summ['G2_p%d' % p] = dict(recordings=nrec, cubes=len(ag_r), agree_truth_render=float(np.mean(ag_g)), agree_truth_real=float(np.mean(ag_r)),
                                          diff_render_minus_real=dlt, within_05=abs(dlt) <= .05)
                rows.append(dict(row='TIER0_GT_CUBE G2 (R-C6)', point=p, subset='G2 sample', readout='v4', n_rec=nrec,
                                 comparison='agreement with truth: render %.4f, real %.4f, render - real %+.4f (|diff| %s .05)' % (
                                     np.mean(ag_g), np.mean(ag_r), dlt, '<=' if abs(dlt) <= .05 else '>'),
                                 verdict='descriptive' if nrec >= 10 else 'low n'))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(L.OO + '/tables/cube_rows_score%s.csv' % tag, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
    summ['rows_read'] = sorted('%s_p%d' % k for k in reads)
    json.dump(summ, open(RD / ('summary%s.json' % tag), 'w'), indent=1)
    for r in rows:
        if r['subset'] == 'all' and r['readout'] == 'v4' or r['subset'] == 'G2 sample':
            if r['comparison']:
                print('+%d %-40s %s [%s]' % (r['point'], r['row'], r['comparison'], r['verdict']))
            else:
                print('+%d %-18s rec %3d m %3d s %3d  H3 %.3f [%.3f,%.3f]  F3 %.3f [%.3f,%.3f]  d %.2f  real H %.3f F %.3f [%s]' % (
                    r['point'], r['row'], r['n_rec'], r['n_moved'], r['n_stayed'], r['H3'], r['H3_lo'], r['H3_hi'], r['F3'], r['F3_lo'],
                    r['F3_hi'], r['dprime'], r['real_H'], r['real_F'], r['verdict']))


if __name__ == '__main__':
    if sys.argv[1] == 'read':
        cmd_read(sys.argv[sys.argv.index('--row') + 1], int(sys.argv[sys.argv.index('--point') + 1]), '_interim' if '--interim' in sys.argv else '')
    else:
        cmd_score('_interim' if '--interim' in sys.argv else '')
