"""Card F step 1 (read-out v2): per-pin raw quantities on the REAL frames of the 126 dev recordings, for the diagnosis of the
v1 read-out (readout_rule.read) and for the v2 variants. CPU only. No generated clip is read.
Frames: camera A (readout_real.json "frames"): reference A = t_turn frame + masks; R = real t_return frame; P = t_turn-1 (the
previous look frame). Per pin (region = t_turn mask eroded 2 px, as v1):
  v1 quantities: frac_R, frac_A (identical frame), frac_P  (share of region pixels with s>=0.25 and hue within 25 deg of hk)
  keep_R, keep_P: of the region pixels that match at t_turn (s>=0.25, dh<=25 in A), the share that still match in R / P
  mad_R, mad_P: mean |RGB difference| (grey levels, mean over channels) in the region, R vs A and P vs A
  diagnosis only (labels at t_return, never used by a read-out): own_R = share of the region still carrying pin k's id in R,
  other_R = share carrying another object's id in R (occlusion), bg_R = share with no id.
  n_reg, sat_A (share saturated at t_turn), edge_px (region bbox distance to image border), area rank.
    PYTHONPATH=/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/src python readout2_diag.py [--quick]
Writes oov2/sys/readout2/features.json (refuses to overwrite).
"""
import json, os, sys
import numpy as np
from scipy.ndimage import binary_erosion

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/deps/code/released-from-rest/results/render_test/e3_readout')
from readout_rule import read, hsv  # noqa: E402
from rfr.gen3c_bridge import gs_cache as g, scene_memory as sm  # noqa: E402

OO = '/pscratch/sd/b/bobby/rfr_b/oov2'
DEST = OO + '/sys/readout2/features.json'


def match(F, reg, hk):
    h, s, _ = hsv(F)
    dh = np.abs((h[reg] - hk + 180) % 360 - 180)
    return (s[reg] >= 0.25) & (dh <= 25)


def main():
    assert not any(k.startswith('RFR_') for k in os.environ), 'clean environment (as the readers)'
    quick = '--quick' in sys.argv
    if os.path.exists(DEST) and not quick:
        sys.exit('refusing to overwrite ' + DEST)
    rr = json.load(open(OO + '/T3/readout_real.json'))
    scenes = sorted(rr['frames'])[: 2 if quick else None]
    rows, chk = [], [0, 0]
    for s in scenes:
        fr = rr['frames'][s]; seq = g.Seq(s)
        A = sm.Cam(seq, fr['camera'], fr['t_turn']); R = sm.Cam(seq, fr['camera'], fr['t_return'])
        P = sm.Cam(seq, fr['camera'], fr['t_turn'] - 1)
        pins = sorted(int(k) for k in rr['pins'][s])
        o_R, _ = read(R.rgb, A, pins); o_A, _ = read(A.rgb, A, pins); o_P, _ = read(P.rgb, A, pins)
        hA, sA, _ = hsv(A.rgb)
        H, W = A.ids.shape
        for k in pins:
            reg = binary_erosion(A.ids == k, iterations=2)
            if k not in o_R:
                continue
            sat = sA[reg] >= 0.25
            hk = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(hA[reg][sat])))))
            mA = match(A.rgb, reg, hk); mR = match(R.rgb, reg, hk); mP = match(P.rgb, reg, hk)
            nA = int(mA.sum())
            ys, xs = np.nonzero(reg)
            idsR = R.ids[reg]
            v = rr['pins'][s][str(k)]
            chk[0] += 1; chk[1] += int(v['moved'] == (not o_R[k]['stayed']) and abs(v['frac'] - o_R[k]['frac']) < 1e-9)
            rows.append(dict(scene=s, obj=k, truth=int(v['truth']), v1_moved_R=not o_R[k]['stayed'],
                             frac_R=o_R[k]['frac'], frac_A=o_A[k]['frac'], frac_P=o_P[k]['frac'],
                             n_match_A=nA, keep_R=float((mR & mA).sum() / nA) if nA else None,
                             keep_P=float((mP & mA).sum() / nA) if nA else None,
                             mad_R=float(np.abs(R.rgb[reg].astype(float) - A.rgb[reg].astype(float)).mean()),
                             mad_P=float(np.abs(P.rgb[reg].astype(float) - A.rgb[reg].astype(float)).mean()),
                             own_R=float((idsR == k).mean()), other_R=float(((idsR != k) & (idsR != 0)).mean()),
                             bg_R=float((idsR == 0).mean()), n_reg=int(reg.sum()), sat_A=float(sat.mean()),
                             edge_px=int(min(xs.min(), ys.min(), W - 1 - xs.max(), H - 1 - ys.max())),
                             bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
        print(s[-5:], len(pins), flush=True)
    print('reproduction of readout_real.json (moved and frac):', chk[1], 'of', chk[0])
    if not quick:
        os.makedirs(os.path.dirname(DEST), exist_ok=True)
        json.dump(dict(source='code/readout2_diag.py', reproduced=chk, rows=rows), open(DEST, 'w'))
    else:
        print(json.dumps(rows[:3]))


main()
